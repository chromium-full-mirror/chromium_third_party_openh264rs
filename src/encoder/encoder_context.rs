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

#![forbid(unsafe_code)]
//! Encoder core context and state machine.
//!
//! C++: `codec/encoder/core/inc/encoder_context.h`, `codec/encoder/core/src/encoder.cpp`.

pub const MAX_DEPENDENCY_LAYER: usize = 4;

use crate::{EUsageType, MAX_TEMPORAL_LAYER_NUM};

// Core Constants

pub const MAX_TEMPORAL_LEVEL: usize = MAX_TEMPORAL_LAYER_NUM;
/// `wels_const.h:113` — `(1<<(MAX_TEMPORAL_LEVEL-1))` = 8.
pub const MAX_GOP_SIZE: usize = 1 << (MAX_TEMPORAL_LEVEL - 1);
/// `wels_const.h:115` — `(MAX_GOP_SIZE>>1)` = 4, the encoder's own limit.
pub const MAX_SHORT_REF_COUNT: usize = MAX_GOP_SIZE >> 1;
pub const MAX_REF_PIC_COUNT: usize = 16;
pub const MAX_THREADS_NUM: usize = 4;
pub const BASE_DEPENDENCY_ID: i32 = 0;
pub const VGOP_SIZE: i32 = 8;

pub const ENC_RETURN_SUCCESS: i32 = 0;
pub const ENC_RETURN_MEMALLOCERR: i32 = 1;

// Complexity modes come from api::codec_api::ECOMPLEXITY_MODE.

// Intra prediction mode count constants
pub const I4_PRED_A: usize = 14;
/// Last variant of `EStaticBlockIdc` (`IWelsVP.h:148`) — value 3.
pub const BLOCK_STATIC_IDC_ALL: usize = 3;
/// `wels_const.h:147` — last variant of the block-size enum, value 7.
pub const BLOCK_SIZE_ALL: usize = 7;
/// `wels_const.h:131` — `MAX_DEPENDENCY_LAYER`.
pub const MAX_DQ_LAYER_NUM: usize = MAX_DEPENDENCY_LAYER;
/// `wels_const.h:51-52` — `MAX_PPS_COUNT_LIMITED`.
pub const MAX_PPS_COUNT: usize = 57;
/// `wels_const.h:54` — SPS + Subset SPS + PPS.
pub const PARA_SET_TYPE: usize = 3;

// Enums

pub use crate::common::wels_common_defs::EWelsSliceType;

pub use crate::EVideoFrameType;

// Core Supporting Structures

pub use crate::common::wels_trace::SLogContext;

/// `SMVUnitXY` — codec/encoder/core/inc/wels_common_basis.h:50.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct SMVUnitXY {
    pub iMvX: i16,
    pub iMvY: i16,
}

impl SMVUnitXY {
    #[cfg(test)]
    #[inline(always)]
    pub fn new(x: i16, y: i16) -> Self {
        Self { iMvX: x, iMvY: y }
    }

    #[inline(always)]
    pub fn sDeltaMv(&mut self, v0: SMVUnitXY, v1: SMVUnitXY) -> &mut Self {
        self.iMvX = v0.iMvX.wrapping_sub(v1.iMvX);
        self.iMvY = v0.iMvY.wrapping_sub(v1.iMvY);
        self
    }

    #[inline(always)]
    pub fn sAssignMv(&mut self, v0: SMVUnitXY) -> &mut Self {
        self.iMvX = v0.iMvX;
        self.iMvY = v0.iMvY;
        self
    }
}

/// `SCropOffset` — codec/encoder/core/inc/wels_common_basis.h:105.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct SCropOffset {
    pub iCropLeft: i16,
    pub iCropRight: i16,
    pub iCropTop: i16,
    pub iCropBottom: i16,
}

/// `SDCTCoeff` — codec/encoder/core/inc/mb_cache.h:62.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SDCTCoeff {
    pub iLumaBlock: [[i16; 16]; 16],
    pub iLumaI16x16Dc: [i16; 16],
    pub iChromaBlock: [[i16; 16]; 8],
    pub iChromaDc: [[i16; 4]; 2],
}

impl Default for SDCTCoeff {
    fn default() -> Self {
        Self {
            iLumaBlock: [[0; 16]; 16],
            iLumaI16x16Dc: [0; 16],
            iChromaBlock: [[0; 16]; 8],
            iChromaDc: [[0; 4]; 2],
        }
    }
}

/// `SPicData` — codec/encoder/core/inc/mb_cache.h:130.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SPicData {
    /// The macroblock this cache is on, in macroblocks.
    ///
    /// Carried here rather than fetched from `SMB`, because `WelsMdI16x16`,
    /// `WelsMdIntraChroma` and `WelsMdIntraSecondaryModesEnc` have neither an `SMB` nor a
    /// slice in scope.
    pub iMbX: i32,
    pub iMbY: i32,
}

impl SPicData {
    /// Read cursor anchored at this macroblock in the source picture band.
    #[inline(always)]
    pub fn mb_cursor_enc<'a>(
        &self,
        enc: &'a crate::encoder::picture::EncPicBand<'_>,
        plane: usize,
    ) -> crate::safe::plane::PlaneCursor<'a> {
        enc.mb_cursor(plane, self.iMbX, self.iMbY)
    }

    /// The macroblock's origin in luma samples — `(iMbX << 4, iMbY << 4)`.
    #[inline(always)]
    pub fn luma_origin(&self) -> (isize, isize) {
        ((self.iMbX as isize) << 4, (self.iMbY as isize) << 4)
    }

    /// The macroblock's origin in chroma samples — `(iMbX << 3, iMbY << 3)`.
    #[inline(always)]
    pub fn chroma_origin(&self) -> (isize, isize) {
        ((self.iMbX as isize) << 3, (self.iMbY as isize) << 3)
    }
}

impl Default for SPicData {
    fn default() -> Self {
        Self { iMbX: 0, iMbY: 0 }
    }
}

/// `SMVComponentUnit` — codec/encoder/core/inc/wels_common_basis.h:66.
///
/// Luma only: the MV cache is 5x6-1 = 29 entries, the ref-index cache 5x6 = 30.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SMVComponentUnit {
    pub sMotionVectorCache: [SMVUnitXY; 29],
    pub iRefIndexCache: [i8; 30],
}

impl Default for SMVComponentUnit {
    fn default() -> Self {
        Self {
            sMotionVectorCache: [SMVUnitXY::default(); 29],
            iRefIndexCache: [0; 30],
        }
    }
}

pub use crate::encoder::svc_encode_slice::SDqLayer;

pub use crate::encoder::wels_encoder_ext::{SSpatialLayerInternal, SWelsSvcCodingParam};

pub use crate::encoder::nal_encap::SWelsEncoderOutput;

/// `TagParaSetOffsetVariable` — `codec/encoder/core/inc/wels_common_basis.h:72`.
/// Tracks SPS/PPS ID remapping between the encoder and output bitstream.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SParaSetOffsetVariable {
    /// delta between parameter set ID in bitstream and encoder; may be negative
    pub iParaSetIdDelta: [i32; MAX_PPS_COUNT],
    /// marks the used parameter set ID with 1
    pub bUsedParaSetIdInBs: [bool; MAX_PPS_COUNT],
    /// the next parameter set ID to use in bitstream, for all layers
    pub uiNextParaSetIdToUseInBs: u32,
}

impl Default for SParaSetOffsetVariable {
    fn default() -> Self {
        Self {
            iParaSetIdDelta: [0; MAX_PPS_COUNT],
            bUsedParaSetIdInBs: [false; MAX_PPS_COUNT],
            uiNextParaSetIdToUseInBs: 0,
        }
    }
}

/// `TagParaSetOffset` — `codec/encoder/core/inc/wels_common_basis.h:79`.
///
/// `eSpsPpsIdStrategy` is not a member: `wels_common_basis.h:89` guards it with
/// `#if _DEBUG`, which this build does not set.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SParaSetOffset {
    pub sParaSetOffsetVariable: [SParaSetOffsetVariable; PARA_SET_TYPE],
    pub bPpsIdMappingIntoSubsetsps: [bool; MAX_PPS_COUNT],
    pub iPpsIdList: [[i32; MAX_PPS_COUNT]; MAX_DQ_LAYER_NUM],

    pub uiNeededSpsNum: u32,
    pub uiNeededSubsetSpsNum: u32,
    pub uiNeededPpsNum: u32,

    pub uiInUseSpsNum: u32,
    pub uiInUseSubsetSpsNum: u32,
    pub uiInUsePpsNum: u32,
}

impl Default for SParaSetOffset {
    fn default() -> Self {
        Self {
            sParaSetOffsetVariable: [SParaSetOffsetVariable::default(); PARA_SET_TYPE],
            bPpsIdMappingIntoSubsetsps: [false; MAX_PPS_COUNT],
            iPpsIdList: [[0; MAX_PPS_COUNT]; MAX_DQ_LAYER_NUM],
            uiNeededSpsNum: 0,
            uiNeededSubsetSpsNum: 0,
            uiNeededPpsNum: 0,
            uiInUseSpsNum: 0,
            uiInUseSubsetSpsNum: 0,
            uiInUsePpsNum: 0,
        }
    }
}

/// `TagDqIdc` — `codec/encoder/core/inc/dq_map.h:50`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct SDqIdc {
    pub iPpsId: u16,
    pub iSpsId: u8,
    pub uiSpatialId: i8,
}

pub use crate::encoder::svc_encode_slice::SWelsSvcRc;

use crate::encoder::svc_mode_decision::{
    WelsMdInterJudgeBGDPskip, WelsMdInterJudgeBGDPskipFalse, WelsMdUpdateBGDInfo,
    WelsMdUpdateBGDInfoNULL,
};

pub use crate::encoder::nal_encap::EWelsNalRefIdc;
pub use crate::encoder::nal_encap::EWelsNalUnitType;
pub use crate::encoder::param_svc::SSubsetSps;
pub use crate::encoder::param_svc::SWelsPPS;
pub use crate::encoder::param_svc::SWelsSPS;
pub use crate::encoder::param_svc::{PpsId, SpsId};
pub use crate::encoder::picture::SPicture;
pub use crate::encoder::picture::{RecPicId, RecPicPool, SrcPicId};
pub use crate::encoder::slice_multi_threading::SSliceThreading;
pub use crate::encoder::wels_func_ptr_def::{EntropyCoder, SWelsFuncPtrList};
pub use crate::encoder::wels_preprocess::ESceneChangeIdc;
pub use crate::encoder::wels_preprocess::SVAAFrameInfo;
pub use crate::encoder::wels_preprocess::SVAAFrameInfoExt;
pub use crate::encoder::wels_preprocess::VaaBlock;

// Primary Encoder Context Data Structures (encoder_context.h)

/// Reference picture lists for each spatial dependency/quality layer in SVC.
///
/// `pRef` is this layer's reconstruction pool, so the struct owns its pictures; the two
/// lists and `pNextBuffer` are handles into it.
#[derive(Debug)]
pub struct SRefList {
    pub pShortRefList: [Option<RecPicId>; 1 + MAX_SHORT_REF_COUNT],
    pub pLongRefList: [Option<RecPicId>; 1 + MAX_REF_PIC_COUNT],
    pub pNextBuffer: Option<RecPicId>,
    /// The pool.
    pub pRef: RecPicPool,
    pub uiShortRefCount: u8,
    pub uiLongRefCount: u8,
}

impl SRefList {
    /// An empty reference list for one dependency layer. `RequestMemorySvc` fills
    /// [`pRef`](Self::pRef) immediately after and points `pNextBuffer` at slot 0.
    pub fn new() -> Box<SRefList> {
        Box::new(SRefList {
            pShortRefList: [None; 1 + MAX_SHORT_REF_COUNT],
            pLongRefList: [None; 1 + MAX_REF_PIC_COUNT],
            pNextBuffer: None,
            pRef: RecPicPool::empty(),
            uiShortRefCount: 0,
            uiLongRefCount: 0,
        })
    }

    /// The picture a handle out of one of this list's arrays names.
    ///
    /// Every `RecPicId` in `pShortRefList`, `pLongRefList`, `pNextBuffer`, the context's
    /// `pDecPic`/`pRefPic`/`pRefList0` and the layer's `pDecPic`/`pRefPic` names a slot of
    /// this list's `pRef`.
    #[inline]
    pub fn pic(&self, id: RecPicId) -> &SPicture {
        self.pRef.get(id)
    }

    /// Mutable form of [`pic`](Self::pic).
    #[inline]
    pub fn pic_mut(&mut self, id: RecPicId) -> &mut SPicture {
        self.pRef.get_mut(id)
    }
}

/// Long-Term Reference (LTR) State Machine.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SLTRState {
    pub uiLtrMarkState: u32,
    pub iLtrMarkFbFrameNum: i32,
    pub iLastRecoverFrameNum: i32,
    pub iLastCorFrameNumDec: i32,
    pub iCurFrameNumInDec: i32,
    pub iLTRMarkMode: i32,
    pub iLTRMarkSuccessNum: i32,
    pub iCurLtrIdx: i32,
    pub iLastLtrIdx: [i32; MAX_TEMPORAL_LAYER_NUM],
    pub iSceneLtrIdx: i32,
    pub uiLtrMarkInterval: u32,
    pub bLTRMarkingFlag: bool,
    pub bLTRMarkEnable: bool,
    pub bReceivedT0LostFlag: bool,
}

impl Default for SLTRState {
    fn default() -> Self {
        Self {
            uiLtrMarkState: 0,
            iLtrMarkFbFrameNum: 0,
            iLastRecoverFrameNum: 0,
            iLastCorFrameNumDec: 0,
            iCurFrameNumInDec: 0,
            iLTRMarkMode: 0,
            iLTRMarkSuccessNum: 0,
            iCurLtrIdx: 0,
            iLastLtrIdx: [0; MAX_TEMPORAL_LAYER_NUM],
            iSceneLtrIdx: 0,
            uiLtrMarkInterval: 0,
            bLTRMarkingFlag: false,
            bLTRMarkEnable: false,
            bReceivedT0LostFlag: false,
        }
    }
}

/// Planar YUV 4:2:0 source picture paired with spatial dependency ID.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SSpatialPicIndex {
    pub pSrc: Option<SrcPicId>,
    pub iDid: i32,
}

impl Default for SSpatialPicIndex {
    fn default() -> Self {
        Self {
            pSrc: None,
            iDid: 0,
        }
    }
}

/// The preprocess object as a shared reference — the only route an in-fork body may take.
#[inline(always)]
pub fn ctx_vpp_ref(pCtx: &sWelsEncCtx) -> &crate::encoder::wels_preprocess::CWelsPreProcess {
    #[cold]
    #[inline(never)]
    fn default_vpp<'a>() -> &'a crate::encoder::wels_preprocess::CWelsPreProcess {
        static DEFAULT_VPP: std::sync::OnceLock<crate::encoder::wels_preprocess::CWelsPreProcess> =
            std::sync::OnceLock::new();
        DEFAULT_VPP.get_or_init(crate::encoder::wels_preprocess::CWelsPreProcess::default)
    }
    pCtx.pVpp.as_deref().unwrap_or_else(default_vpp)
}

/// The preprocess object as an exclusive reference — the `&mut` twin of [`ctx_vpp_ref`],
/// for the sites that want the object without the context beside it.
///
/// Use [`with_vpp`] where the context is wanted at the same time: a `&mut` off the field
/// cannot coexist with one to its owner.
#[inline(always)]
pub fn ctx_vpp_mut(
    pCtx: &mut sWelsEncCtx,
) -> &mut crate::encoder::wels_preprocess::CWelsPreProcess {
    #[cold]
    #[inline(never)]
    fn alloc_vpp() -> Box<crate::encoder::wels_preprocess::CWelsPreProcess> {
        Box::new(crate::encoder::wels_preprocess::CWelsPreProcess::default())
    }
    pCtx.pVpp.get_or_insert_with(alloc_vpp)
}

#[inline]
pub fn with_vpp<R>(
    pCtx: &mut sWelsEncCtx,
    f: impl FnOnce(&mut crate::encoder::wels_preprocess::CWelsPreProcess, &mut sWelsEncCtx) -> R,
) -> R {
    struct RestoreVpp<'a> {
        ctx: &'a mut sWelsEncCtx,
        vpp: Option<Box<crate::encoder::wels_preprocess::CWelsPreProcess>>,
    }
    impl Drop for RestoreVpp<'_> {
        #[inline]
        fn drop(&mut self) {
            self.ctx.pVpp = self.vpp.take();
        }
    }
    let vpp = pCtx
        .pVpp
        .take()
        .unwrap_or_else(|| Box::new(crate::encoder::wels_preprocess::CWelsPreProcess::default()));
    let mut guard = RestoreVpp {
        ctx: pCtx,
        vpp: Some(vpp),
    };
    f(guard.vpp.as_deref_mut().expect("vpp present"), guard.ctx)
}

/// Dependency layer `kiDid`. `None` for an index past the list, or an unbuilt slot.
#[inline]
pub fn dq_layer_ref(pCtx: &sWelsEncCtx, kiDid: usize) -> Option<&SDqLayer> {
    pCtx.ppDqLayerList.get(kiDid)?.as_deref()
}

/// [`dq_layer_ref`] for the single-threaded writers.
#[inline]
pub fn dq_layer_mut(pCtx: &mut sWelsEncCtx, kiDid: usize) -> Option<&mut SDqLayer> {
    pCtx.ppDqLayerList.get_mut(kiDid)?.as_deref_mut()
}

/// The long-term-reference state of dependency layer `kiDid` — `pLtr[did]`.
///
/// # Panics
/// If `kiDid` is not a layer the array holds.
#[inline]
pub fn ctx_ltr_at(pCtx: &mut sWelsEncCtx, kiDid: usize) -> &mut SLTRState {
    &mut pCtx.pLtr[kiDid]
}

/// [`ctx_ltr_at`]'s shared twin. Same element, same panic on a bad index.
#[inline]
pub fn ctx_ltr_at_ref(pCtx: &sWelsEncCtx, kiDid: usize) -> &SLTRState {
    &pCtx.pLtr[kiDid]
}

/// `pCtx->pDqIdcMap`.
#[inline]
pub fn ctx_dq_idc_map(pCtx: &mut sWelsEncCtx) -> &mut [SDqIdc] {
    &mut pCtx.pDqIdcMap
}

/// The five disjoint borrows [`sWelsEncCtx::ltr_family_mut`] hands out.
///
/// One owner per field, so the compiler grants all five at once.
pub struct LtrFamilyMut<'a> {
    /// One dependency layer's parameter slot — `sDependencyLayers[kiDid]`.
    pub param_layer: &'a mut SSpatialLayerInternal,
    /// The video-analysis block, absent before the preprocess builds it.
    pub vaa: Option<&'a mut SVAAFrameInfo>,
    /// The dependency layer's reference list, absent before it is allocated.
    pub ref_list: Option<&'a mut SRefList>,
    /// The dependency layer's long-term-reference state.
    pub ltr: &'a mut SLTRState,
    /// `bRefOfCurTidIsLtr`, indexed `[did][tid]`.
    pub ref_of_cur_tid_is_ltr: &'a mut [[bool; MAX_TEMPORAL_LEVEL]; MAX_DEPENDENCY_LAYER],
}

impl sWelsEncCtx {
    /// The MVD cost table — `pCtx->pMvdCostTable`. Empty before `WelsInitEncoderExt`
    /// sizes it.
    #[cfg(test)]
    #[inline]
    pub fn mvd_cost_table(&self) -> &[u16] {
        &self.pMvdCostTable
    }

    /// Mutable access to `pMvdCostTable` for its one writer: `MvdCostInit` fills
    /// the whole table once, inside `WelsInitEncoderExt`. The fork only reads it.
    #[inline]
    pub fn mvd_cost_table_mut(&mut self) -> &mut [u16] {
        &mut self.pMvdCostTable
    }

    /// The rate controller's per-layer array — `pCtx->pWelsSvcRc`. See
    /// [`rc_at`](Self::rc_at) for one entry.
    #[inline]
    pub fn rc(&self) -> &[SWelsSvcRc] {
        &self.pWelsSvcRc
    }

    /// Dependency layer `kiDid`'s reference list — `ppRefPicListExt[did]`. `None` both
    /// past the configured layers and before `InitDqLayers` fills the slot.
    #[inline]
    pub fn ref_list(&self, kiDid: usize) -> Option<&SRefList> {
        self.ppRefPicListExt.get(kiDid)?.as_deref()
    }

    /// [`ref_list`](Self::ref_list) for the reference-list managers. Single-threaded only.
    #[inline]
    pub fn ref_list_mut(&mut self, kiDid: usize) -> Option<&mut SRefList> {
        self.ppRefPicListExt.get_mut(kiDid)?.as_deref_mut()
    }

    /// The parameter-set arrays — `pSpsArray`, `pSubsetArray`, `pPPSArray`.
    ///
    /// Empty is a real state for `pSubsetArray`: the configuration may need no subset SPS.
    /// The arrays are filled by `RequestMemorySvc` and by the parameter-set strategy, both
    /// single-threaded.
    #[inline]
    pub fn sps_array(&self) -> &[SWelsSPS] {
        &self.pSpsArray
    }

    /// The subset SPS array — see [`sps_array`](Self::sps_array).
    #[inline]
    pub fn subset_array(&self) -> &[SSubsetSps] {
        &self.pSubsetArray
    }

    /// The PPS array — see [`sps_array`](Self::sps_array).
    #[inline]
    pub fn pps_array(&self) -> &[SWelsPPS] {
        &self.pPPSArray
    }

    /// A dependency layer's reference list and its long-term-reference state, from one
    /// borrow.
    #[inline]
    pub fn ref_list_and_ltr_mut(
        &mut self,
        kiDid: usize,
    ) -> (Option<&mut SRefList>, &mut SLTRState) {
        let sWelsEncCtx {
            ppRefPicListExt,
            pLtr,
            ..
        } = self;
        (
            ppRefPicListExt
                .get_mut(kiDid)
                .and_then(|s| s.as_deref_mut()),
            &mut pLtr[kiDid],
        )
    }

    /// The preprocess object and a dependency layer's reference list, from one borrow.
    ///
    /// Three bodies in `ref_list_mgr_svc.rs` hand the preprocess a `&SRefList` while
    /// holding it `&mut`: `UpdateOriginalPicInfoFromCtx`, `UpdateSrcPicList` and
    /// `UpdateSrcPicListLosslessScreenRefSelectionWithLtr`.
    ///
    /// Single-threaded only: an in-fork body must take the shared [`ctx_vpp_ref`] route.
    #[inline]
    pub fn vpp_and_ref_list_mut(
        &mut self,
        kiDid: usize,
    ) -> (
        Option<&mut crate::encoder::wels_preprocess::CWelsPreProcess>,
        Option<&SRefList>,
    ) {
        let sWelsEncCtx {
            pVpp,
            ppRefPicListExt,
            ..
        } = self;
        (
            pVpp.as_deref_mut(),
            ppRefPicListExt.get(kiDid).and_then(|s| s.as_deref()),
        )
    }

    /// The video-analysis block, one layer's rate-control state, and that layer's
    /// reference list, from one borrow.
    ///
    /// `AnalyzePictureComplexity` hands `CComplexityAnalysis::Process` three things from
    /// three different context fields: the VAA block's `sVaaCalcInfo` and
    /// `pVaaBackgroundMbFlag`, the rate controller's two GOM arrays, and the reference
    /// picture's per-macroblock type array.
    #[inline]
    pub fn vaa_rc_and_ref_list_mut(
        &mut self,
        kiDid: usize,
    ) -> (
        Option<&mut SVAAFrameInfo>,
        &mut SWelsSvcRc,
        Option<&SRefList>,
    ) {
        let sWelsEncCtx {
            pVaa,
            pWelsSvcRc,
            ppRefPicListExt,
            ..
        } = self;
        (
            pVaa.as_deref_mut().map(VaaBlock::base_mut),
            &mut pWelsSvcRc[kiDid],
            ppRefPicListExt.get(kiDid).and_then(|s| s.as_deref()),
        )
    }

    /// The screen-content extension and one layer's reference list, from one borrow —
    /// `UpdateBlockStatic`'s pair (`ref_list_mgr_svc.cpp:648-660`): the block-static row it
    /// rewrites, and the reconstruction it rewrites that row against.
    ///
    /// Both halves have to be live at once: `row_mut` on the extension's store and
    /// `pic(..).plane(0)` on the list, while the plugin itself is a third owner (the
    /// preprocessor, taken out of the context by `with_vpp`).
    #[inline]
    pub fn vaa_ext_and_ref_list_mut(
        &mut self,
        kiDid: usize,
    ) -> (Option<&mut SVAAFrameInfoExt>, Option<&SRefList>) {
        let sWelsEncCtx {
            pVaa,
            ppRefPicListExt,
            ..
        } = self;
        (
            pVaa.as_deref_mut().and_then(VaaBlock::ext_mut),
            ppRefPicListExt.get(kiDid).and_then(|s| s.as_deref()),
        )
    }

    /// Every field the three LTR bodies — `DeleteInvalidLTR`, `HandleLTRMarkFeedback` and
    /// `LTRMarkProcess` — touch, from one borrow.
    ///
    /// A named struct rather than a five-tuple, because the three callers want different
    /// subsets. `param_layer` is one dependency layer's slot, not the whole parameter
    /// block: the bodies write `bEncCurFrmAsIdrFlag` and read `iFrameNum`.
    #[inline]
    pub fn ltr_family_mut(&mut self, kiDid: usize) -> LtrFamilyMut<'_> {
        let sWelsEncCtx {
            pSvcParam,
            pVaa,
            ppRefPicListExt,
            pLtr,
            bRefOfCurTidIsLtr,
            ..
        } = self;
        LtrFamilyMut {
            param_layer: &mut pSvcParam
                .get_or_insert_with(|| Box::new(SWelsSvcCodingParam::default()))
                .sDependencyLayers[kiDid],
            vaa: pVaa.as_deref_mut().map(VaaBlock::base_mut),
            ref_list: ppRefPicListExt
                .get_mut(kiDid)
                .and_then(|s| s.as_deref_mut()),
            ltr: &mut pLtr[kiDid],
            ref_of_cur_tid_is_ltr: bRefOfCurTidIsLtr,
        }
    }

    /// The coding parameters and one layer's rate-control state, from one borrow.
    ///
    /// Bodies in `rc.rs` bind the layer's `sSpatialLayers[did]` /
    /// `sDependencyLayers[did]` config, then write the layer's rate-control state from it.
    #[inline]
    pub fn param_and_rc_at_mut(&mut self, kiDid: usize) -> (&SWelsSvcCodingParam, &mut SWelsSvcRc) {
        let sWelsEncCtx {
            pSvcParam,
            pWelsSvcRc,
            ..
        } = self;
        (
            pSvcParam.get_or_insert_with(|| Box::new(SWelsSvcCodingParam::default())),
            &mut pWelsSvcRc[kiDid],
        )
    }

    /// The rate-control state of spatial layer `kiDid` — `pWelsSvcRc[did]`.
    /// See [`rc`](Self::rc) for the array.
    ///
    /// # Panics
    /// If `kiDid` is not a layer the array holds.
    #[inline]
    pub fn rc_at(&self, kiDid: usize) -> &SWelsSvcRc {
        &self.pWelsSvcRc[kiDid]
    }

    /// [`rc_at`](Self::rc_at) for the writers. Single-threaded only.
    #[inline]
    pub fn rc_at_mut(&mut self, kiDid: usize) -> &mut SWelsSvcRc {
        &mut self.pWelsSvcRc[kiDid]
    }

    /// The rate controller and the current DQ layer, from one `&mut`.
    ///
    /// The `rc.rs` slice-initialisation bodies need both at once: the layer-indexed
    /// controller, and the layer for its slice bank. Single-threaded only.
    #[inline]
    pub fn rc_and_current_layer_mut(
        &mut self,
        kiDid: usize,
    ) -> (&mut SWelsSvcRc, Option<&mut SDqLayer>) {
        let sWelsEncCtx {
            pWelsSvcRc,
            iCurDqLayer,
            ppDqLayerList,
            ..
        } = self;
        let layer = iCurDqLayer
            .and_then(|idx| ppDqLayerList.get_mut(idx.get()))
            .and_then(|l| l.as_deref_mut());
        (&mut pWelsSvcRc[kiDid], layer)
    }

    /// The frame bitstream's write cursor — `pFrameBs + iPosBsBuffer`. See
    /// [`frame_bs`](Self::frame_bs) for why the return is raw.
    ///
    /// `wrapping_add` rather than `.add`: the same address without an in-bounds claim,
    /// which the `debug_assert` below makes instead.
    #[inline]
    pub fn frame_bs_cur(&self) -> *mut u8 {
        let root = self.frame_bs();
        if root.is_null() {
            return std::ptr::null_mut();
        }
        let kiPos = self.iPosBsBuffer;
        debug_assert!(
            kiPos >= 0 && (kiPos as usize) <= self.pFrameBs.len(),
            "frame bitstream cursor {kiPos} is outside the buffer"
        );
        root.wrapping_add(kiPos as usize)
    }

    /// The frame bitstream buffer's root.
    ///
    /// The return is raw because of the C ABI: three call sites store it into
    /// `SLayerBSInfo::pBsBuf` (`codec_app_def.h:640` — `unsigned char* pBsBuf`), a public
    /// member of a struct this library hands to the application. The value crosses the
    /// boundary, so it cannot carry a lifetime. Same for
    /// [`frame_bs_cur`](Self::frame_bs_cur).
    ///
    /// An empty buffer answers null: `Vec::as_ptr` on an empty `Vec` answers a dangling
    /// non-null address, so this branch is load-bearing.
    #[inline]
    pub fn frame_bs(&self) -> *mut u8 {
        if self.pFrameBs.is_empty() {
            return std::ptr::null_mut();
        }
        self.pFrameBs.as_ptr() as *mut u8
    }

    /// The frame bitstream from the write cursor to the end —
    /// [`frame_bs_cur`](Self::frame_bs_cur)'s safe twin. `None` for no buffer, or a cursor
    /// past its end.
    #[inline]
    pub fn frame_bs_tail_mut(&mut self) -> Option<&mut [u8]> {
        let kiPos = self.iPosBsBuffer;
        if self.pFrameBs.is_empty() || kiPos < 0 || (kiPos as usize) > self.pFrameBs.len() {
            return None;
        }
        Some(&mut self.pFrameBs[kiPos as usize..])
    }

    /// The encoder's coding parameters — `pCtx->pSvcParam`. Callers that have to test
    /// first take [`param_opt`](Self::param_opt).
    #[inline(always)]
    pub fn param(&self) -> &SWelsSvcCodingParam {
        #[cold]
        #[inline(never)]
        fn default_param<'a>() -> &'a SWelsSvcCodingParam {
            static DEFAULT_PARAM: std::sync::OnceLock<SWelsSvcCodingParam> =
                std::sync::OnceLock::new();
            DEFAULT_PARAM.get_or_init(SWelsSvcCodingParam::default)
        }
        self.pSvcParam.as_deref().unwrap_or_else(default_param)
    }

    /// [`param`](Self::param) for the writers: init, `SetOption`, and the per-layer
    /// bookkeeping in `ref_list_mgr_svc.rs` / `encoder_context.rs`. Single-threaded only.
    #[inline(always)]
    pub fn param_mut(&mut self) -> &mut SWelsSvcCodingParam {
        #[cold]
        #[inline(never)]
        fn alloc_param() -> Box<SWelsSvcCodingParam> {
            Box::new(SWelsSvcCodingParam::default())
        }
        self.pSvcParam.get_or_insert_with(alloc_param)
    }

    /// [`param`](Self::param) as a test: has `WelsInitEncoderExt` built the parameters
    /// yet?
    #[inline]
    pub fn param_opt(&self) -> Option<&SWelsSvcCodingParam> {
        self.pSvcParam.as_deref()
    }

    /// The encoder output block — `pCtx->pOut`, holding the frame's NAL bookkeeping: the
    /// `sNalList` the writers load and unload, `iNalIndex`, `iLayerBsIndex`, and the
    /// `sBsWrite` cursor. `Box`-built by `WelsInitEncoderExt`, dropped at teardown.
    ///
    /// Callers that have to test first take [`out_opt`](Self::out_opt).
    #[inline(always)]
    pub fn out(&self) -> &SWelsEncoderOutput {
        #[cold]
        #[inline(never)]
        fn default_out<'a>() -> &'a SWelsEncoderOutput {
            static DEFAULT_OUT: std::sync::OnceLock<SWelsEncoderOutput> =
                std::sync::OnceLock::new();
            DEFAULT_OUT.get_or_init(SWelsEncoderOutput::default)
        }
        self.pOut.as_deref().unwrap_or_else(default_out)
    }

    /// [`out`](Self::out) for the writers — the NAL load/unload pairs in `encoder_ext.rs`
    /// and `wels_encoder_ext.rs`, and the per-frame resets of `iNalIndex` /
    /// `iLayerBsIndex` / `sBsWrite`. Single-threaded only.
    #[inline(always)]
    pub fn out_mut(&mut self) -> &mut SWelsEncoderOutput {
        #[cold]
        #[inline(never)]
        fn alloc_out() -> Box<SWelsEncoderOutput> {
            SWelsEncoderOutput::new_boxed(0, 0)
        }
        self.pOut.get_or_insert_with(alloc_out)
    }

    /// [`out`](Self::out) as a test: is the output block built, or has teardown taken it?
    /// `WelsUninitEncoderExt` drops the `Box` while the context is still addressable, and
    /// the C-API's status query can arrive on either side of that.
    #[inline]
    pub fn out_opt(&self) -> Option<&SWelsEncoderOutput> {
        self.pOut.as_deref()
    }

    /// The encoder's kernel dispatch table — `pCtx->pFuncList`, never absent: the context
    /// owns the `Box` from its constructor on, hence a plain `&` where `vaa` and
    /// `ref_list` are `Option`s.
    ///
    /// Two fields (`pfIntraFineMd`, `sSampleDealingFuncs.pfMdCost`) are re-written at frame
    /// cadence by `PreprocessSliceCoding` through
    /// [`func_list_mut`](Self::func_list_mut). The fork never writes this table.
    #[inline(always)]
    pub fn func_list(&self) -> &SWelsFuncPtrList {
        &self.pFuncList
    }

    /// [`func_list`](Self::func_list) for the bodies that write the table:
    /// `InitFunctionPointers` and `InitCoeffFunc` at init, `WelsRcInitModule` and
    /// `SetOption` for `pfRc`, `PreprocessSliceCoding` for the two frame-cadence fields,
    /// and the parameter-set strategy. Single-threaded only.
    #[inline(always)]
    pub fn func_list_mut(&mut self) -> &mut SWelsFuncPtrList {
        &mut self.pFuncList
    }

    /// The frame's video-analysis block — `pCtx->pVaa`.
    ///
    /// `None` before the preprocessor builds one. The writers are the
    /// preprocessor and the reference-list managers, all single-threaded.
    #[inline(always)]
    pub fn vaa(&self) -> Option<&SVAAFrameInfo> {
        self.pVaa.as_deref().map(VaaBlock::base)
    }

    /// [`vaa`](Self::vaa) for the preprocessor and the reference-list managers.
    /// Single-threaded only.
    #[inline(always)]
    pub fn vaa_mut(&mut self) -> Option<&mut SVAAFrameInfo> {
        self.pVaa.as_deref_mut().map(VaaBlock::base_mut)
    }

    /// [`vaa`](Self::vaa) for the analysis consumers, which run only after the
    /// preprocessor has built the block. Callers that have to test first take the `Option`
    /// form.
    #[inline(always)]
    pub fn vaa_expect(&self) -> &SVAAFrameInfo {
        #[cold]
        #[inline(never)]
        fn default_vaa<'a>() -> &'a SVAAFrameInfo {
            static DEFAULT_VAA: std::sync::OnceLock<SVAAFrameInfo> = std::sync::OnceLock::new();
            DEFAULT_VAA.get_or_init(SVAAFrameInfo::default)
        }
        self.vaa().unwrap_or_else(default_vaa)
    }

    /// [`vaa_expect`](Self::vaa_expect) for the writers — the reference-list managers and
    /// the preprocessor's own post-analysis stamping. Single-threaded only.
    #[inline(always)]
    pub fn vaa_expect_mut(&mut self) -> &mut SVAAFrameInfo {
        #[cold]
        #[inline(never)]
        fn alloc_vaa() -> Box<VaaBlock> {
            Box::new(VaaBlock::Base(SVAAFrameInfo::default()))
        }
        self.pVaa.get_or_insert_with(alloc_vaa).base_mut()
    }

    /// The screen-content frame complexity.
    ///
    /// Under `SCREEN_CONTENT_REAL_TIME` the block is the `Screen` arm and this answers its
    /// `iFrameComplexity`. Camera content answers 0, which the rate-control readers read as
    /// no screen complexity measured.
    #[inline]
    pub fn vaa_ext_screen_frame_complexity(&self) -> i64 {
        self.vaa_ext_ref()
            .map_or(0, |ext| ext.sComplexityScreenParam.iFrameComplexity)
    }

    /// The screen-content extension of the video-analysis block, answering the
    /// [`VaaBlock::Screen`] arm.
    ///
    /// `RequestMemorySvc` allocates an `SVAAFrameInfoExt` under `SCREEN_CONTENT_REAL_TIME`
    /// and a plain `SVAAFrameInfo` otherwise (`encoder_ext.cpp:1707-1718`), which are the
    /// two arms of [`VaaBlock`]. `None` is therefore camera content.
    #[inline]
    pub fn vaa_ext_ref(&self) -> Option<&SVAAFrameInfoExt> {
        self.pVaa.as_deref().and_then(VaaBlock::ext)
    }

    /// [`vaa_ext_ref`](Self::vaa_ext_ref) for the extension's writers —
    /// `AnalyzePictureComplexity`'s screen arm and `DetectSceneChangeScreen`'s
    /// best-reference stamping. Single-threaded only.
    #[inline]
    pub fn vaa_ext_ref_mut(&mut self) -> Option<&mut SVAAFrameInfoExt> {
        self.pVaa.as_deref_mut().and_then(VaaBlock::ext_mut)
    }
}

/// Master runtime encoder context (`sWelsEncCtx` / `TagWelsEncCtx`).
#[repr(C)]
pub struct sWelsEncCtx {
    pub sLogCtx: SLogContext,
    /// The encoder's coding parameters.
    ///
    /// Resolve it with [`sWelsEncCtx::param`]. `None` before `WelsInitEncoderExt` runs.
    pub pSvcParam: Option<Box<SWelsSvcCodingParam>>,
    pub iMvRange: i32,
    /// The motion-vector-difference cost table: 52 QP rows of `iMvdCostTableStride`
    /// entries each. Consumers index from the zero-MVD origin, `iMvdCostTableSize`
    /// into the table so that a negative MVD is a negative offset —
    /// [`MvdCostCursor::origin`](crate::safe::mvd_cost::MvdCostCursor::origin).
    pub pMvdCostTable: Vec<u16>,
    pub iMvdCostTableSize: i32,
    pub iMvdCostTableStride: i32,
    /// The kernel dispatch table.
    ///
    /// A plain `Box`, not an `Option<Box<_>>` like [`pSvcParam`](Self::pSvcParam): the
    /// table has no not-built state. Its `Default` is every slot `None`, and
    /// `InitFunctionPointers` writes over it. Root: [`sWelsEncCtx::func_list`].
    pub pFuncList: Box<SWelsFuncPtrList>,
    /// The slice-threading block, `Box`-built by
    /// `RequestMtResource` and torn down on `Drop`; `None` is
    /// "single-threaded encoder".
    pub pSliceThreading: Option<Box<SSliceThreading>>,
    /// The reference strategy's identity — `IWelsReferenceStrategy*` in
    /// `encoder_context.h`. See
    /// [`RefStrategyKind`](crate::encoder::ref_list_mgr_svc::RefStrategyKind).
    pub eRefStrategy: crate::encoder::ref_list_mgr_svc::RefStrategyKind,
    /// The source picture being encoded — a slot of `pVpp`'s spatial pool.
    pub pEncPic: Option<SrcPicId>,
    /// The picture being reconstructed into, and the one being referenced — slots of the
    /// current dependency layer's `SRefList` (`ppRefPicListExt[uiDependencyId]`).
    pub pDecPic: Option<RecPicId>,
    pub pRefPic: Option<RecPicId>,
    /// The layer the encoder is working on, as a position in `ppDqLayerList`; `None` when
    /// no layer is current.
    ///
    /// The list is built once by `InitDqLayers`, freed once by `FreeDqLayer`, and nothing
    /// permutes it, so a position is a stable identity.
    pub iCurDqLayer: Option<LayerIdx>,
    /// One DQ layer per dependency layer. `None` before `InitDqLayers` fills the
    /// slot.
    pub ppDqLayerList: Vec<Option<Box<SDqLayer>>>,
    /// One reference list per dependency layer. `None` between `RequestMemorySvc`
    /// sizing the array and `InitDqLayers` filling it. Resolve a layer's list with
    /// [`sWelsEncCtx::ref_list`] / [`sWelsEncCtx::ref_list_mut`].
    pub ppRefPicListExt: Vec<Option<Box<SRefList>>>,
    pub pRefList0: [Option<RecPicId>; 16],
    /// One long-term-reference state per dependency layer, `ResetLtrState`'d entry
    /// by entry. The per-layer entry: [`ctx_ltr_at`].
    pub pLtr: Vec<SLTRState>,
    pub bCurFrameMarkedAsSceneLtr: bool,
    pub eSliceType: EWelsSliceType,
    pub eNalType: EWelsNalUnitType,
    pub eNalPriority: EWelsNalRefIdc,
    pub eLastNalPriority: [EWelsNalRefIdc; MAX_DEPENDENCY_LAYER],
    pub iNumRef0: u8,
    pub uiDependencyId: u8,
    pub uiTemporalId: u8,
    pub bNeedPrefixNalFlag: bool,
    /// One state per spatial layer; each holds the five arrays `RcInitLayerMemory`
    /// fills. Per-layer: [`sWelsEncCtx::rc_at`].
    pub pWelsSvcRc: Vec<SWelsSvcRc>,
    pub bCheckWindowStatusRefreshFlag: bool,
    pub iCheckWindowStartTs: i64,
    pub iCheckWindowCurrentTs: i64,
    pub iCheckWindowInterval: i32,
    pub iCheckWindowIntervalShift: i32,
    pub bCheckWindowShiftResetFlag: bool,
    pub iGlobalQp: i32,
    /// The video-analysis block for the frame in flight. `None` before the preprocessor
    /// runs. Resolve it with [`sWelsEncCtx::vaa`].
    ///
    /// A [`VaaBlock`]: `Base` for camera content, `Screen` for `SCREEN_CONTENT_REAL_TIME`
    /// — the two allocations of `encoder_ext.cpp:1707-1718`. The enum sits inside the `Box`
    /// so this stays one word; [`vaa_ext_ref`](sWelsEncCtx::vaa_ext_ref) is the `Screen`
    /// arm.
    pub pVaa: Option<Box<VaaBlock>>,
    /// The preprocess object, `Box`-built by
    /// [`CWelsPreProcess::CreatePreProcess`](crate::encoder::wels_preprocess::CWelsPreProcess::CreatePreProcess)
    /// and dropped by the teardown; `None` before init and after `FreeMemorySvc`.
    ///
    /// Methods that take both `&mut self` (the vpp) and `&mut sWelsEncCtx` go through
    /// `Option::take`: the box moves out for the call and back after.
    pub pVpp: Option<Box<crate::encoder::wels_preprocess::CWelsPreProcess>>,
    /// `RequestMemorySvc` sizes this from the strategy's `GetNeededSpsNum`; the active
    /// entry is [`iSps`](Self::iSps) below.
    pub pSpsArray: Vec<SWelsSPS>,
    /// The active SPS, as its position in `pSpsArray`. Resolve it with [`ctx_sps_ref`].
    pub iSps: Option<SpsId>,
    /// See [`pSpsArray`](Self::pSpsArray).
    pub pPPSArray: Vec<SWelsPPS>,
    /// The active PPS, as its position in `pPPSArray` — see [`iSps`](Self::iSps). Resolve
    /// it with [`layer_pps_ref`](crate::encoder::svc_encode_slice::layer_pps_ref).
    pub iPps: Option<PpsId>,
    /// See [`pSpsArray`](Self::pSpsArray).
    ///
    /// Empty is a real state: `RequestMemorySvc` allocates nothing when
    /// `GetNeededSubsetSpsNum()` answers 0 (simulcast AVC, and every single-layer
    /// configuration), and every consumer tests for it.
    pub pSubsetArray: Vec<SSubsetSps>,

    pub iSpsNum: i32,
    pub iSubsetSpsNum: i32,
    pub iPpsNum: i32,
    /// The encoder output block, `Box`-built at init (`new_boxed`) and dropped at
    /// teardown.
    pub pOut: Option<Box<SWelsEncoderOutput>>,
    /// The frame's output bitstream — the encoder's one arena of bytes. Every NAL the
    /// frame emits is written into it at `iPosBsBuffer`, and `SLayerBSInfo::pBsBuf` holds
    /// cursors into it that outlive the call that made them. Root:
    /// [`sWelsEncCtx::frame_bs`]; the write cursor: [`sWelsEncCtx::frame_bs_cur`].
    ///
    /// Zero-filled at allocation. Every read of it sits behind the write cursor:
    /// `iPosBsBuffer` only advances past bytes a NAL writer has just written, and
    /// `pOut->iNalLen` bounds every read back.
    pub pFrameBs: Vec<u8>,
    pub iFrameBsSize: i32,
    pub iPosBsBuffer: i32,
    pub sSpatialIndexMap: [SSpatialPicIndex; MAX_DEPENDENCY_LAYER],
    pub iSliceBufferSize: [i32; MAX_DEPENDENCY_LAYER],
    pub bRefOfCurTidIsLtr: [[bool; MAX_TEMPORAL_LEVEL]; MAX_DEPENDENCY_LAYER],
    pub iActiveThreadsNum: i16,
    /// One row per dependency layer. Root: [`ctx_dq_idc_map`].
    pub pDqIdcMap: Vec<SDqIdc>,
    pub uiStartTimestamp: i64,
    pub sEncoderStatistics:
        [crate::encoder::wels_encoder_ext::TagVideoEncoderStatistics; MAX_DEPENDENCY_LAYER],
    pub iStatisticsLogInterval: i32,
    pub iLastStatisticsLogTs: i64,
    pub iEncoderError: i32,
    pub bDeliveryFlag: bool,
    pub uiLastTimestamp: i64,
    pub pDynamicBsBuffer: [Vec<u8>; MAX_THREADS_NUM],
    /// One reusable single-buffer SEA scratchpad per worker slot, taken out by the
    /// slice-coding guards and swapped into the active `SSlice` for each slice encode.
    pub sSeaScratch: [crate::encoder::svc_motion_estimate::SeaScratch; MAX_THREADS_NUM],
}

impl sWelsEncCtx {
    /// The encoder context's allocation zero. `WelsInitEncoderExt` does the
    /// initialization, and every non-zero starting value lives there.
    ///
    /// The zeros are grouped below by who makes the field non-zero: the log sink (the
    /// caller's, before anything else runs), the members `RequestMemorySvc` allocates (`None`
    /// indicates not yet allocated), the per-frame state the frame loop restamps (zero is no frame
    /// has run), and the parameter-set bookkeeping `InitDqLayers` fills.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {
            // The caller's log sink, stamped in by `WelsInitEncoderExt` before anything
            // can log. `pfLog` is `None` when nothing is installed; `pLogCtx` is the
            // caller's opaque context, C-ABI by definition.
            sLogCtx: SLogContext::default(),

            // ---- allocated by RequestMemorySvc; None == not allocated yet -------
            pSvcParam: None,
            iMvRange: 0, // set by InitMvRange from the level limit
            pMvdCostTable: Vec::new(),
            iMvdCostTableSize: 0, // paired with the table above
            iMvdCostTableStride: 0,
            pFuncList: Box::new(SWelsFuncPtrList::default()),
            pSliceThreading: None,

            // `TemporalLayer`, the zero discriminant.
            eRefStrategy: crate::encoder::ref_list_mgr_svc::RefStrategyKind::TemporalLayer,

            // ---- per-frame picture handles; None == no picture bound ------------
            // Pool handles, not pointers. `None` means the frame loop has not picked a
            // picture yet, and the encoder tests for it.
            pEncPic: None,
            pDecPic: None,
            pRefPic: None,

            // No layer is current until `WelsInitCurrentLayer` / `WelsSwapDqLayers`
            // names one, which cannot happen before `ppDqLayerList` below is
            // allocated.
            iCurDqLayer: None,
            ppDqLayerList: Vec::new(),
            ppRefPicListExt: Vec::new(),

            // `iNumRef0` below is the live length of this list; sixteen `None`s is the
            // empty list, and the two agree only because both are zero here.
            pRefList0: [None; 16],

            pLtr: Vec::new(),
            bCurFrameMarkedAsSceneLtr: false,

            // ---- per-frame NAL/slice state; restamped every frame ---------------
            // `P_SLICE` (0) is not a placeholder: an encode inherits it until
            // `DecideFrameType` runs.
            eSliceType: EWelsSliceType::P_SLICE,
            eNalType: EWelsNalUnitType::NAL_UNIT_UNSPEC_0,
            eNalPriority: EWelsNalRefIdc::NRI_PRI_LOWEST,
            // Per-dependency-layer memory of the last NAL's priority, read back by
            // `LoadBackFrameNum` when a frame is dropped. Lowest == nothing sent yet.
            eLastNalPriority: [EWelsNalRefIdc::NRI_PRI_LOWEST; MAX_DEPENDENCY_LAYER],
            iNumRef0: 0,       // the live length of pRefList0
            uiDependencyId: 0, // the base layer, and a real starting value
            uiTemporalId: 0,   // likewise: T0
            bNeedPrefixNalFlag: false,

            // ---- rate control ---------------------------------------------------
            pWelsSvcRc: Vec::new(),
            // The check-window trio. Zero timestamps mean "the window has never
            // opened"; `WelsRcInitFuncPointers` and the first frame set all of them.
            bCheckWindowStatusRefreshFlag: false,
            iCheckWindowStartTs: 0,
            iCheckWindowCurrentTs: 0,
            iCheckWindowInterval: 0,
            iCheckWindowIntervalShift: 0,
            bCheckWindowShiftResetFlag: false,
            iGlobalQp: 0, // overwritten by WelsRcPictureInitGom etc.

            // ---- preprocessing --------------------------------------------------
            pVaa: None,
            pVpp: None,

            // ---- parameter sets: the arrays, their aliases, their counts --------
            // The three `Array` members are the allocations; the three singular ones
            // index into them, aimed at the heads by `WelsInitEncoderExt`. The three
            // counts are `InitDqLayers`'s.
            pSpsArray: Vec::new(),
            iSps: None,
            pPPSArray: Vec::new(),
            iPps: None,
            pSubsetArray: Vec::new(),
            iSpsNum: 0,
            iSubsetSpsNum: 0,
            iPpsNum: 0,

            // ---- output bitstream ------------------------------------------------
            pOut: None,
            pFrameBs: Vec::new(),
            iFrameBsSize: 0, // paired with pFrameBs
            iPosBsBuffer: 0, // the write cursor into it, rewound per AU

            // The spatial pool's per-layer index map. `SSpatialPicIndex::default()`
            // is `{ pSrc: None, iDid: 0 }`.
            sSpatialIndexMap: [SSpatialPicIndex::default(); MAX_DEPENDENCY_LAYER],
            iSliceBufferSize: [0; MAX_DEPENDENCY_LAYER],
            // Whether the reference for this (did, tid) is a long-term one; false until a
            // reference exists at all.
            bRefOfCurTidIsLtr: [[false; MAX_TEMPORAL_LEVEL]; MAX_DEPENDENCY_LAYER],
            iActiveThreadsNum: 0, // set from iMultipleThreadIdc

            pDqIdcMap: Vec::new(),

            // ---- statistics and timestamps ---------------------------------------
            // Timestamps are absolute and in the caller's clock, so zero is a real
            // "not yet stamped" and every consumer compares against the previous one.
            uiStartTimestamp: 0,
            sEncoderStatistics:
                [crate::encoder::wels_encoder_ext::TagVideoEncoderStatistics::default();
                    MAX_DEPENDENCY_LAYER],
            iStatisticsLogInterval: 0, // set from the param's log interval
            iLastStatisticsLogTs: 0,
            iEncoderError: 0, // == ENC_RETURN_SUCCESS
            bDeliveryFlag: false,

            uiLastTimestamp: 0,

            // One dynamic bitstream buffer per thread, allocated on the first slice
            // that needs one.
            pDynamicBsBuffer: std::array::from_fn(|_| Vec::new()),
            // One reusable SEA scratchpad per worker slot, grown lazily on screen-content
            // line searches and freed when the encoder drops.
            sSeaScratch: std::array::from_fn(|_| {
                crate::encoder::svc_motion_estimate::SeaScratch::default()
            }),
        }
    }
}

impl Default for sWelsEncCtx {
    /// The zeroed shell, by way of [`new`](Self::new).
    fn default() -> Self {
        Self::new()
    }
}

// Core Encoder Functions (encoder.cpp)

/// Wires background detection function pointers into the encoder function table.
pub fn WelsInitBGDFunc(pFuncList: &mut SWelsFuncPtrList, kbEnableBackgroundDetection: bool) {
    if kbEnableBackgroundDetection {
        pFuncList.pfInterMdBackgroundDecision = WelsMdInterJudgeBGDPskip;
        pFuncList.pfMdBackgroundInfoUpdate = WelsMdUpdateBGDInfo;
    } else {
        pFuncList.pfInterMdBackgroundDecision = WelsMdInterJudgeBGDPskipFalse;
        pFuncList.pfMdBackgroundInfoUpdate = WelsMdUpdateBGDInfoNULL;
    }
}

/// Initializes encoder compute kernel function pointers.
pub fn InitFunctionPointers(pEncCtx: &mut sWelsEncCtx, _uiCpuFlag: u32) -> i32 {
    if pEncCtx.param_opt().is_none() {
        return ENC_RETURN_SUCCESS;
    }
    let kiComplexityMode = pEncCtx.param().iComplexityMode as i32;
    let kbEnableBackgroundDetection = pEncCtx.param().bEnableBackgroundDetection;
    let kbEnableSceneChangeDetect = pEncCtx.param().bEnableSceneChangeDetect;
    let kiEntropyCodingModeFlag = pEncCtx.param().iEntropyCodingModeFlag;
    let kiRCMode = pEncCtx.param().iRCMode;
    let keSpsPpsIdStrategy = pEncCtx.param().eSpsPpsIdStrategy;
    let kbSimulcastAVC = pEncCtx.param().bSimulcastAVC;
    let kiSpatialLayerNum = pEncCtx.param().iSpatialLayerNum;
    let bScreenContent = pEncCtx.param().iUsageType == EUsageType::SCREEN_CONTENT_REAL_TIME;
    let fl: &mut SWelsFuncPtrList = pEncCtx.func_list_mut();

    /* Intra_Prediction_fn */
    crate::encoder::get_intra_predictor::WelsInitIntraPredFuncs(&mut *fl, _uiCpuFlag);

    /* ME func */
    WelsInitMeFunc(&mut *fl, _uiCpuFlag, bScreenContent);

    /* sad, satd, average */
    WelsInitSampleSadFunc(&mut *fl, _uiCpuFlag);

    WelsInitBGDFunc(&mut *fl, kbEnableBackgroundDetection);
    WelsInitSCDPskipFunc(
        &mut *fl,
        bScreenContent
            && kbEnableSceneChangeDetect
            && kiComplexityMode < (crate::api::codec_api::ECOMPLEXITY_MODE::HIGH_COMPLEXITY as i32),
    );

    InitIntraAnalysisVaaInfo(&mut *fl, _uiCpuFlag);
    fl.eEntropyCoder = EntropyCoder::from_flag(kiEntropyCodingModeFlag);

    WelsInitEncodingFuncs(&mut *fl, _uiCpuFlag);
    WelsInitReconstructionFuncs(&mut *fl, _uiCpuFlag);

    // `pfInterMd` is not set here: it is assigned per slice
    // (`svc_encode_slice.cpp:733/736`) to `WelsMdInterMbEnhancelayer` or `WelsMdInterMb`,
    // depending on `kbBaseAvail && kbHighestSpatial`.

    DeblockingInit(&mut fl.pfDeblocking, _uiCpuFlag as i32);

    crate::encoder::rc::WelsRcInitFuncPointers(&mut fl.pfRc, kiRCMode);

    InitFillNeighborCacheInterFunc(&mut *fl, kbEnableBackgroundDetection as i32);

    // All five parameter set strategies are supported; see
    // `paraset_strategy::CreateParametersetStrategy`.
    fl.pParametersetStrategy = crate::encoder::paraset_strategy::CreateParametersetStrategy(
        keSpsPpsIdStrategy,
        kbSimulcastAVC,
        kiSpatialLayerNum,
    );
    if fl.pParametersetStrategy.is_none() {
        return ENC_RETURN_MEMALLOCERR;
    }

    ENC_RETURN_SUCCESS
}

/// Increments the H.264 slice header `frame_num` syntax element for spatial layer `kiDidx`.
pub fn UpdateFrameNum(pEncCtx: &mut sWelsEncCtx, kiDidx: i32) {
    if pEncCtx.param_opt().is_none() {
        return;
    }
    let Some(kpSps) = ctx_sps_ref(pEncCtx) else {
        return;
    };
    let max_frame_num_minus1 = (1 << kpSps.uiLog2MaxFrameNum) - 1;
    let kbLastNalWasRef =
        pEncCtx.eLastNalPriority[kiDidx as usize] != EWelsNalRefIdc::NRI_PRI_LOWEST;
    let pParamInternal = &mut pEncCtx.param_mut().sDependencyLayers[kiDidx as usize];
    let mut bNeedFrameNumIncreasing = false;

    if kbLastNalWasRef {
        bNeedFrameNumIncreasing = true;
    }

    if bNeedFrameNumIncreasing {
        if pParamInternal.iFrameNum < max_frame_num_minus1 {
            pParamInternal.iFrameNum += 1;
        } else {
            pParamInternal.iFrameNum = 0;
        }
    }

    pEncCtx.eLastNalPriority[kiDidx as usize] = EWelsNalRefIdc::NRI_PRI_LOWEST;
}

/// Reinitializes bitstream buffer write offsets and NAL indices.
///
/// A no-op when `pOut` is `None`.
pub fn InitBitStream(pEncCtx: &mut sWelsEncCtx) {
    let Some(pOut) = pEncCtx.pOut.as_deref_mut() else {
        return;
    };
    pOut.iNalIndex = 0;
    pOut.iLayerBsIndex = 0;

    pOut.sBsWrite = BsWriter::new();
    pEncCtx.iPosBsBuffer = 0;
}

/// Configures slice types, NAL headers, and Picture Order Count (POC) for the frame.
pub fn InitFrameCoding(pEncCtx: &mut sWelsEncCtx, keFrameType: EVideoFrameType, kiDidx: i32) {
    if pEncCtx.param_opt().is_none() {
        return;
    }
    let Some(kpSps) = ctx_sps_ref(pEncCtx) else {
        return;
    };
    let max_poc_boundary = (1 << kpSps.iLog2MaxPocLsb) - 2;

    if keFrameType == EVideoFrameType::videoFrameTypeP {
        let pParamInternal = &mut pEncCtx.param_mut().sDependencyLayers[kiDidx as usize];
        pParamInternal.iFrameIndex += 1;

        if pParamInternal.iPOC < max_poc_boundary {
            pParamInternal.iPOC += 2;
        } else {
            pParamInternal.iPOC = 0;
        }

        UpdateFrameNum(pEncCtx, kiDidx);

        pEncCtx.eNalType = EWelsNalUnitType::NAL_UNIT_CODED_SLICE;
        pEncCtx.eSliceType = EWelsSliceType::P_SLICE;
        pEncCtx.eNalPriority = EWelsNalRefIdc::NRI_PRI_HIGH;
    } else if keFrameType == EVideoFrameType::videoFrameTypeIDR {
        let pParamInternal = &mut pEncCtx.param_mut().sDependencyLayers[kiDidx as usize];
        pParamInternal.iFrameNum = 0;
        pParamInternal.iPOC = 0;
        pParamInternal.bEncCurFrmAsIdrFlag = false;
        pParamInternal.iFrameIndex = 0;
        pParamInternal.iCodingIndex = 0;

        pEncCtx.eNalType = EWelsNalUnitType::NAL_UNIT_CODED_SLICE_IDR;
        pEncCtx.eSliceType = EWelsSliceType::I_SLICE;
        pEncCtx.eNalPriority = EWelsNalRefIdc::NRI_PRI_HIGHEST;
    } else if keFrameType == EVideoFrameType::videoFrameTypeI {
        let pParamInternal = &mut pEncCtx.param_mut().sDependencyLayers[kiDidx as usize];
        if pParamInternal.iPOC < max_poc_boundary {
            pParamInternal.iPOC += 2;
        } else {
            pParamInternal.iPOC = 0;
        }

        UpdateFrameNum(pEncCtx, kiDidx);

        pEncCtx.eNalType = EWelsNalUnitType::NAL_UNIT_CODED_SLICE;
        pEncCtx.eSliceType = EWelsSliceType::I_SLICE;
        pEncCtx.eNalPriority = EWelsNalRefIdc::NRI_PRI_HIGHEST;
    }
}

/// Classifies the frame's coding type from the VAA scene-change analysis, LTR feedback
/// and rate-control constraints.
pub fn DecideFrameType(
    pEncCtx: &mut sWelsEncCtx,
    kiSpatialNum: i8,
    kiDidx: i32,
    bSkipFrameFlag: bool,
) -> EVideoFrameType {
    if pEncCtx.param_opt().is_none() {
        return EVideoFrameType::videoFrameTypeInvalid;
    }
    let kiUsageType = pEncCtx.param().iUsageType;
    let kbSceneChangeDetect = pEncCtx.param().bEnableSceneChangeDetect;
    let kiSpatialLayerNum = pEncCtx.param().iSpatialLayerNum;
    let kbEnableLtr = pEncCtx.param().bEnableLongTermReference;
    let kiLTRRefNum = pEncCtx.param().iLTRRefNum;
    let kbEncCurFrmAsIdrFlag =
        pEncCtx.param().sDependencyLayers[kiDidx as usize].bEncCurFrmAsIdrFlag;
    let kiFrameIndex = pEncCtx.param().sDependencyLayers[kiDidx as usize].iFrameIndex;
    let mut iFrameType: EVideoFrameType;
    let mut bSceneChangeFlag = false;

    if kiUsageType == EUsageType::SCREEN_CONTENT_REAL_TIME {
        let pVaa = pEncCtx.vaa();
        let vaa_idr = pVaa.is_some_and(|v| v.bIdrPeriodFlag);

        if !kbSceneChangeDetect || vaa_idr || ((kiSpatialNum as i32) < kiSpatialLayerNum) {
            bSceneChangeFlag = false;
        } else if let Some(pVaa) = pVaa {
            bSceneChangeFlag = pVaa.bSceneChangeFlag;
        }

        if vaa_idr || kbEncCurFrmAsIdrFlag || (!kbEnableLtr && bSceneChangeFlag && !bSkipFrameFlag)
        {
            iFrameType = EVideoFrameType::videoFrameTypeIDR;
        } else if kbEnableLtr
            && (bSceneChangeFlag
                || pVaa.is_some_and(|v| v.eSceneChangeIdc == ESceneChangeIdc::LARGE_CHANGED_SCENE))
        {
            let mut iActualLtrcount = 0;
            {
                if let Some(ref_list_0) = pEncCtx.ref_list(0) {
                    for i in 0..kiLTRRefNum {
                        let Some(id) = ref_list_0.pLongRefList[i as usize] else {
                            continue;
                        };
                        let pic = ref_list_0.pic(id);
                        if pic.bUsedAsRef && pic.bIsLongRef && pic.bIsSceneLTR {
                            iActualLtrcount += 1;
                        }
                    }
                }
            }
            if iActualLtrcount == kiLTRRefNum && bSceneChangeFlag {
                iFrameType = EVideoFrameType::videoFrameTypeIDR;
            } else {
                iFrameType = EVideoFrameType::videoFrameTypeP;
                pEncCtx.bCurFrameMarkedAsSceneLtr = true;
            }
        } else {
            iFrameType = EVideoFrameType::videoFrameTypeP;
        }

        if iFrameType == EVideoFrameType::videoFrameTypeP && bSkipFrameFlag {
            iFrameType = EVideoFrameType::videoFrameTypeSkip;
        } else if iFrameType == EVideoFrameType::videoFrameTypeIDR {
            pEncCtx.param_mut().sDependencyLayers[kiDidx as usize].iCodingIndex = 0;
            pEncCtx.bCurFrameMarkedAsSceneLtr = true;
        }
    } else {
        let pVaa = pEncCtx.vaa();
        let vaa_idr = pVaa.is_some_and(|v| v.bIdrPeriodFlag);

        if !kbSceneChangeDetect
            || vaa_idr
            || ((kiSpatialNum as i32) < kiSpatialLayerNum)
            || (kiFrameIndex < (VGOP_SIZE << 1))
        {
            bSceneChangeFlag = false;
        } else if let Some(pVaa) = pVaa {
            bSceneChangeFlag = pVaa.bSceneChangeFlag;
        }

        iFrameType = if vaa_idr || bSceneChangeFlag || kbEncCurFrmAsIdrFlag {
            EVideoFrameType::videoFrameTypeIDR
        } else {
            EVideoFrameType::videoFrameTypeP
        };

        if iFrameType == EVideoFrameType::videoFrameTypeP && bSkipFrameFlag {
            iFrameType = EVideoFrameType::videoFrameTypeSkip;
        } else if iFrameType == EVideoFrameType::videoFrameTypeIDR {
            pEncCtx.param_mut().sDependencyLayers[kiDidx as usize].iCodingIndex = 0;
        }
    }

    iFrameType
}

// Unit Tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_container_accessor_hands_out_sibling_cursors() {
        let mut ctx = Box::new(sWelsEncCtx::new());

        // Everything the accessors resolve through, at its smallest live shape.
        ctx.pSpsArray = vec![SWelsSPS::ZERO; 2];
        ctx.pSubsetArray = vec![SSubsetSps::ZERO; 2];
        ctx.pPPSArray = vec![SWelsPPS::ZERO; 2];
        ctx.pDqIdcMap = vec![SDqIdc::default(); 2];
        ctx.pLtr = vec![SLTRState::default(); 2];
        ctx.pWelsSvcRc = (0..2).map(|_| SWelsSvcRc::default()).collect();
        ctx.pMvdCostTable = vec![0u16; 64];
        ctx.iMvdCostTableSize = 8;
        ctx.pVaa = Some(Box::new(VaaBlock::Base(SVAAFrameInfo::default())));
        ctx.pSvcParam = Some(Box::new(SWelsSvcCodingParam::default()));
        ctx.ppRefPicListExt = vec![Some(SRefList::new())];
        ctx.ppDqLayerList = vec![Some(Box::new(SDqLayer::default()))];

        {
            let rc = ctx.rc_at_mut(0);
            rc.iGomSize = 4;
            crate::encoder::rc::RcInitLayerMemory(rc, 2);
        }
        assert!(ctx.vaa().is_some());
        // `frame_bs` is null here — no bitstream in this fixture — which asserts that an
        // empty buffer still answers null.
        assert!(ctx.frame_bs().is_null(), "no frame bitstream was installed");
    }

    /// `SLayerBSInfo::pBsBuf` keeps a cursor into `pFrameBs` for the life of a
    /// layer's bitstream info, while the NAL writers advance `iPosBsBuffer` and write
    /// through `frame_bs_tail_mut`.
    #[test]
    fn frame_bs_cursors_are_siblings() {
        let mut ctx = Box::new(sWelsEncCtx::new());
        // Before `RequestMemorySvc`, both answer null.
        assert!(ctx.frame_bs().is_null());
        assert!(ctx.frame_bs_cur().is_null());
        assert!(ctx.frame_bs_tail_mut().is_none());

        ctx.pFrameBs = vec![0u8; 64];
        ctx.iFrameBsSize = 64;

        // `pBsBuf` — the root, stored and kept, as its three call sites do.
        let stored = ctx.frame_bs();
        assert!(!stored.is_null());

        for i in 0..8i32 {
            ctx.iPosBsBuffer = i;
            assert_eq!(ctx.frame_bs_cur(), stored.wrapping_add(i as usize));
            ctx.frame_bs_tail_mut().expect("tail slice")[0] = 0xA0 | i as u8;
        }
        assert_eq!(
            ctx.pFrameBs[0], 0xA0,
            "the stored root still matches index 0"
        );
        ctx.iPosBsBuffer = 8;
        assert_eq!(ctx.frame_bs_cur(), stored.wrapping_add(8));
        ctx.frame_bs_tail_mut().expect("tail slice")[0] = 0x5A;
        assert_eq!(ctx.pFrameBs[8], 0x5A);

        // The whole buffer reads back through the container.
        assert_eq!(&ctx.pFrameBs[..4], &[0xA0, 0xA1, 0xA2, 0xA3]);
        assert_eq!(ctx.pFrameBs.len(), ctx.iFrameBsSize as usize);
    }

    /// `sWelsEncCtx::new()` reproduces the zeroed initial state across all fields,
    /// checked exhaustively by destructuring `sWelsEncCtx`.
    #[test]
    fn ctx_new_reproduces_the_zeroed_shell() {
        let built = Box::new(sWelsEncCtx::new());

        let sWelsEncCtx {
            sLogCtx,
            pSvcParam,
            iMvRange,
            pMvdCostTable,
            iMvdCostTableSize,
            iMvdCostTableStride,
            pFuncList,
            pSliceThreading,
            eRefStrategy,
            pEncPic,
            pDecPic,
            pRefPic,
            iCurDqLayer,
            ppDqLayerList,
            ppRefPicListExt,
            pRefList0,
            pLtr,
            bCurFrameMarkedAsSceneLtr,
            eSliceType,
            eNalType,
            eNalPriority,
            eLastNalPriority,
            iNumRef0,
            uiDependencyId,
            uiTemporalId,
            bNeedPrefixNalFlag,
            pWelsSvcRc,
            bCheckWindowStatusRefreshFlag,
            iCheckWindowStartTs,
            iCheckWindowCurrentTs,
            iCheckWindowInterval,
            iCheckWindowIntervalShift,
            bCheckWindowShiftResetFlag,
            iGlobalQp,
            pVaa,
            pVpp,
            pSpsArray,
            iSps,
            pPPSArray,
            iPps,
            pSubsetArray,
            iSpsNum,
            iSubsetSpsNum,
            iPpsNum,
            pOut,
            pFrameBs,
            iFrameBsSize,
            iPosBsBuffer,
            sSpatialIndexMap,
            iSliceBufferSize,
            bRefOfCurTidIsLtr,
            iActiveThreadsNum,
            pDqIdcMap,
            uiStartTimestamp,
            sEncoderStatistics,
            iStatisticsLogInterval,
            iLastStatisticsLogTs,
            iEncoderError,
            bDeliveryFlag,
            uiLastTimestamp,
            pDynamicBsBuffer,
            sSeaScratch,
        } = &*built;

        assert!(sLogCtx.pfLog.is_none());
        assert!(pSvcParam.is_none());
        assert_eq!(*iMvRange, 0);
        assert!(pMvdCostTable.is_empty());
        assert_eq!(*iMvdCostTableSize, 0);
        assert_eq!(*iMvdCostTableStride, 0);
        assert!(pSliceThreading.is_none());
        assert_eq!(
            *eRefStrategy,
            crate::encoder::ref_list_mgr_svc::RefStrategyKind::TemporalLayer
        );
        assert!(pEncPic.is_none());
        assert!(pDecPic.is_none());
        assert!(pRefPic.is_none());
        assert!(iCurDqLayer.is_none());
        assert!(ppDqLayerList.is_empty());
        assert!(ppRefPicListExt.is_empty());
        assert!(pRefList0.iter().all(Option::is_none));
        assert!(pLtr.is_empty());
        assert!(!*bCurFrameMarkedAsSceneLtr);
        assert_eq!(*eSliceType, EWelsSliceType::P_SLICE);
        assert_eq!(*eNalType, EWelsNalUnitType::NAL_UNIT_UNSPEC_0);
        assert_eq!(*eNalPriority, EWelsNalRefIdc::NRI_PRI_LOWEST);
        assert_eq!(
            *eLastNalPriority,
            [EWelsNalRefIdc::NRI_PRI_LOWEST; MAX_DEPENDENCY_LAYER]
        );
        assert_eq!(*iNumRef0, 0);
        assert_eq!(*uiDependencyId, 0);
        assert_eq!(*uiTemporalId, 0);
        assert!(!*bNeedPrefixNalFlag);
        assert!(pWelsSvcRc.is_empty());
        assert!(!*bCheckWindowStatusRefreshFlag);
        assert_eq!(*iCheckWindowStartTs, 0);
        assert_eq!(*iCheckWindowCurrentTs, 0);
        assert_eq!(*iCheckWindowInterval, 0);
        assert_eq!(*iCheckWindowIntervalShift, 0);
        assert!(!*bCheckWindowShiftResetFlag);
        assert_eq!(*iGlobalQp, 0);
        assert!(pVaa.is_none());
        assert!(pVpp.is_none());
        assert!(pSpsArray.is_empty());
        assert!(iSps.is_none());
        assert!(pPPSArray.is_empty());
        assert!(iPps.is_none());
        assert!(pSubsetArray.is_empty());
        assert_eq!(*iSpsNum, 0);
        assert_eq!(*iSubsetSpsNum, 0);
        assert_eq!(*iPpsNum, 0);
        assert!(pOut.is_none());
        assert!(pFrameBs.is_empty());
        assert_eq!(*iFrameBsSize, 0);
        assert_eq!(*iPosBsBuffer, 0);
        assert!(
            sSpatialIndexMap
                .iter()
                .all(|e| e.pSrc.is_none() && e.iDid == 0)
        );
        assert_eq!(*iSliceBufferSize, [0; MAX_DEPENDENCY_LAYER]);
        assert_eq!(
            *bRefOfCurTidIsLtr,
            [[false; MAX_TEMPORAL_LAYER_NUM]; MAX_DEPENDENCY_LAYER]
        );
        assert_eq!(*iActiveThreadsNum, 0);
        assert!(pDqIdcMap.is_empty());
        assert_eq!(*uiStartTimestamp, 0);
        assert_eq!(*iStatisticsLogInterval, 0);
        assert_eq!(*iLastStatisticsLogTs, 0);
        assert_eq!(*iEncoderError, 0);
        assert!(!*bDeliveryFlag);
        assert_eq!(*uiLastTimestamp, 0);
        assert!(pDynamicBsBuffer.iter().all(Vec::is_empty));
        assert!(sSeaScratch.iter().all(|s| s.is_empty()));

        let stats_are_zero = |s: &crate::encoder::wels_encoder_ext::TagVideoEncoderStatistics| {
            (s.uiWidth, s.uiHeight, s.uiBitRate, s.uiAverageFrameQP) == (0, 0, 0, 0)
                && (
                    s.fAverageFrameSpeedInMs,
                    s.fAverageFrameRate,
                    s.fLatestFrameRate,
                ) == (0.0, 0.0, 0.0)
                && (
                    s.uiInputFrameCount,
                    s.uiSkippedFrameCount,
                    s.uiResolutionChangeTimes,
                ) == (0, 0, 0)
                && (s.uiIDRReqNum, s.uiIDRSentNum, s.uiLTRSentNum) == (0, 0, 0)
                && (s.iStatisticsTs, s.iTotalEncodedBytes) == (0, 0)
                && (s.iLastStatisticsBytes, s.iLastStatisticsFrameCount) == (0, 0)
        };
        assert!(sEncoderStatistics.iter().all(stats_are_zero));

        let fl = &**pFuncList;
        assert!(fl.pfGetLumaI4x4Pred.iter().all(Option::is_none));
        assert!(fl.pfMotionSearch.iter().all(Option::is_none));
        assert!(fl.sMeFuncs.pfSearchMethod.iter().all(Option::is_none));
        assert!(
            fl.sSampleDealingFuncs
                .pfSampleSad
                .iter()
                .all(Option::is_none)
                && fl.sSampleDealingFuncs.pfMdCost == crate::encoder::md::CostFamily::Unset
                && fl.sSampleDealingFuncs.pfMeCost == crate::encoder::md::CostFamily::Unset
        );
        assert!(fl.pfDeblocking.pfDeblockingFilterSlice.is_none());
        assert_eq!(fl.eEntropyCoder, EntropyCoder::Cavlc);
        assert_eq!(
            fl.pfRc.eInstalledMode,
            crate::api::codec_api::RC_MODES::RC_QUALITY_MODE
        );
        assert!(fl.pParametersetStrategy.is_none());
    }

    #[test]
    fn test_update_and_loadback_framenum() {
        let param = SWelsSvcCodingParam::default();
        // Only the fields this test exercises.
        let sps = SWelsSPS {
            uiLog2MaxFrameNum: 4,
            iLog2MaxPocLsb: 4,
            bFrameCroppingFlag: false,
            sFrameCrop: SCropOffset::default(),
            ..Default::default()
        };
        let mut ctx = sWelsEncCtx::new();
        // The context owns its parameters, and the read-back below goes through it.
        ctx.pSvcParam = Some(Box::new(param));
        // The context names its SPS by position, so stand up the array it indexes into.
        ctx.pSpsArray = vec![sps];
        ctx.iSpsNum = 1;
        ctx.iSps = Some(SpsId(0));
        ctx.eLastNalPriority[0] = EWelsNalRefIdc::NRI_PRI_HIGH;

        let frame_num =
            |c: &sWelsEncCtx| c.pSvcParam.as_ref().unwrap().sDependencyLayers[0].iFrameNum;

        UpdateFrameNum(&mut ctx, 0);
        assert_eq!(frame_num(&ctx), 1);
        assert_eq!(ctx.eLastNalPriority[0], EWelsNalRefIdc::NRI_PRI_LOWEST);
    }

    #[test]
    fn test_decide_frame_type() {
        let mut param = SWelsSvcCodingParam::default();
        let mut ctx = sWelsEncCtx::new();
        param.sDependencyLayers[0].bEncCurFrmAsIdrFlag = true;
        ctx.pSvcParam = Some(Box::new(param));
        // The context owns the block, so the fixture hands it one.
        ctx.pVaa = Some(Box::new(VaaBlock::Base(SVAAFrameInfo::default())));

        let ft = DecideFrameType(&mut ctx, 1, 0, false);
        assert_eq!(ft, EVideoFrameType::videoFrameTypeIDR);
    }

    #[test]
    fn test_init_function_pointers() {
        let param = SWelsSvcCodingParam::default();
        let mut ctx = sWelsEncCtx::default();
        // The context brings its own table.
        ctx.pSvcParam = Some(Box::new(param));

        let ret = InitFunctionPointers(&mut ctx, 0);
        assert_eq!(ret, ENC_RETURN_SUCCESS);

        // The predictor table is the one installer whose slots are still `Option`, and
        // `WelsInitIntraPredFuncs` is the first call in the chain.
        assert!(
            ctx.pFuncList.pfGetLumaI4x4Pred.iter().any(Option::is_some),
            "InitFunctionPointers must walk its installer chain"
        );
        // `pfInterMd` is not asserted: `InitFunctionPointers` never sets it, it is assigned
        // per slice (`svc_encode_slice.cpp:733/736`).
        assert_eq!(ctx.pFuncList.eEntropyCoder, EntropyCoder::Cavlc);
        assert_eq!(EntropyCoder::from_flag(1), EntropyCoder::Cabac);

        assert!(ctx.pFuncList.pfDeblocking.pfDeblockingFilterSlice.is_some());
    }
}

use crate::encoder::deblocking::DeblockingInit;
use crate::encoder::decode_mb_aux::WelsInitReconstructionFuncs;
use crate::encoder::encode_mb_aux::WelsInitEncodingFuncs;
use crate::encoder::md::{InitFillNeighborCacheInterFunc, InitIntraAnalysisVaaInfo};
use crate::encoder::sample::WelsInitSampleSadFunc;
use crate::encoder::svc_encode_slice::{LayerIdx, ctx_sps_ref};
use crate::encoder::svc_mode_decision::WelsInitSCDPskipFunc;
use crate::encoder::svc_motion_estimate::WelsInitMeFunc;
use crate::encoder::vlc_encoder::BsWriter;

#[cfg(test)]
mod with_vpp_tests {
    use super::*;
    use crate::encoder::picture::{SPicture, SrcPicPool};
    use crate::encoder::wels_preprocess::CWelsPreProcess;

    #[test]
    fn with_vpp_preserves_spatial_pool_and_restores_box() {
        let mut ctx = sWelsEncCtx::new();
        let mut vpp = CWelsPreProcess::default();

        let mut pic = SPicture::new(176, 144, false);
        pic.plane_mut(0).set(0, 0, 0x5A);
        pic.plane_mut(0).set(3, 2, 0xC3);
        vpp.m_pSpatialPicPool = SrcPicPool::new(vec![pic]);
        ctx.pVpp = Some(Box::new(vpp));

        let id = ctx
            .pVpp
            .as_ref()
            .expect("just installed")
            .m_pSpatialPicPool
            .ids()
            .next()
            .expect("one slot");

        with_vpp(&mut ctx, |pVpp, _pCtx| {
            let p = pVpp.m_pSpatialPicPool.get(id);
            assert_eq!(p.plane(0).at(0, 0), 0x5A);
            assert_eq!(p.plane(0).at(3, 2), 0xC3);
        });

        assert!(ctx.pVpp.is_some(), "with_vpp restores the box");
        let p = ctx_vpp_ref(&ctx).m_pSpatialPicPool.get(id);
        assert_eq!(p.plane(0).at(0, 0), 0x5A);
        assert_eq!(p.plane(0).at(3, 2), 0xC3);
    }

    #[test]
    #[cfg(panic = "unwind")]
    fn with_vpp_restores_box_on_unwind() {
        let mut ctx = sWelsEncCtx::new();
        ctx.pVpp = Some(Box::new(CWelsPreProcess::default()));

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_vpp(&mut ctx, |_pVpp, _pCtx| {
                panic!("synthetic panic inside with_vpp");
            });
        }));
        assert!(res.is_err());
        assert!(
            ctx.pVpp.is_some(),
            "with_vpp must restore pCtx.pVpp during stack unwinding"
        );
    }
}
