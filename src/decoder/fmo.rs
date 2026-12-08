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

//! # OpenH264 Decoder: Flexible Macroblock Ordering (FMO)
//!
//! `codec/decoder/core/inc/fmo.h`, `codec/decoder/core/src/fmo.cpp`.
//!
//! FMO partitions the macroblock grid into up to 8 slice groups for spatial error
//! resilience over lossy packet networks. Map types 0 (interleaved) and 1 (dispersed
//! checkerboard) are supported.

#![deny(unsafe_code)]
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

use crate::decoder::parameter_sets::{SPps, SSps};

// ============================================================================
// Constants, Types & Error Codes
// ============================================================================

/// Macroblock linear 1D raster index type.
pub type MB_XY_T = i32;

/// Maximum number of slice groups allowed per Picture Parameter Set in H.264.
pub const MAX_SLICEGROUP_IDS: u32 = 8;

/// Maximum number of Picture Parameter Sets supported in the decoder context.
pub const MAX_PPS_COUNT: i32 = 256;

use crate::decoder::error_code::{ERR_INFO_INVALID_PARAM, ERR_INFO_UNSUPPORTED_FMOTYPE, ERR_NONE};

/// Flexible Macroblock Ordering (FMO) context structure.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct TagFmo {
    /// Slice group ID per macroblock, `iCountMbNum` long — empty when there is no map.
    pub pMbAllocMap: Vec<u8>,
    /// Total number of macroblocks in the active picture (iMbWidth * iMbHeight).
    pub iCountMbNum: i32,
    /// Frame width in macroblocks for the current allocation map (Type 1 depends on width).
    pub iMbWidth: i32,
    /// Number of slice groups configured for this FMO context (1..8).
    pub iSliceGroupCount: i32,
    /// H.264 slice group map type (0 = Interleaved, 1 = Dispersed, etc.).
    pub iSliceGroupType: i32,
    /// Flag indicating whether this FMO context instance is active.
    pub bActiveFlag: bool,
    /// Padding bytes to maintain 32-bit/64-bit alignment.
    pub uiReserved: [u8; 3],
}

pub type SFmo = TagFmo;

impl Default for TagFmo {
    fn default() -> Self {
        Self {
            pMbAllocMap: Vec::new(),
            iCountMbNum: 0,
            iMbWidth: 0,
            iSliceGroupCount: 0,
            iSliceGroupType: -1,
            bActiveFlag: false,
            uiReserved: [0; 3],
        }
    }
}

// ============================================================================
// Core FMO Map Generation Routines
// ============================================================================

/// Generates the macroblock allocation map for Interleaved Slice Groups (Type 0).
pub fn FmoGenerateMbAllocMapType0(pFmo: &mut TagFmo, pPps: &SPps) -> i32 {
    let uiNumSliceGroups = pPps.uiNumSliceGroups;
    let iMbNum = pFmo.iCountMbNum;
    let pMbAllocMap = &mut pFmo.pMbAllocMap;

    if pMbAllocMap.is_empty()
        || iMbNum <= 0
        || uiNumSliceGroups == 0
        || uiNumSliceGroups > MAX_SLICEGROUP_IDS
    {
        return ERR_INFO_INVALID_PARAM;
    }

    let mut i: i32 = 0;
    while i < iMbNum {
        let mut uiGroup: u8 = 0;
        while (uiGroup as u32) < uiNumSliceGroups && i < iMbNum {
            let kuiRunIdx = pPps.uiRunLength[uiGroup as usize];
            let kiRunIdx = kuiRunIdx as i32;
            if kiRunIdx == 0 || kiRunIdx > iMbNum || kuiRunIdx > iMbNum as u32 {
                return ERR_INFO_INVALID_PARAM;
            }
            let mut j: i32 = 0;
            loop {
                if (i + j) < iMbNum {
                    pMbAllocMap[(i + j) as usize] = uiGroup;
                }
                j += 1;
                if !(j < kiRunIdx && (i + j) < iMbNum) {
                    break;
                }
            }
            i += kiRunIdx;
            uiGroup += 1;
        }
    }

    ERR_NONE
}

/// Generates the macroblock allocation map for Dispersed Slice Groups (Type 1).
pub fn FmoGenerateMbAllocMapType1(pFmo: &mut TagFmo, pPps: &SPps, kiMbWidth: i32) -> i32 {
    let uiNumSliceGroups = pPps.uiNumSliceGroups;
    let iMbNum = pFmo.iCountMbNum;
    let pMbAllocMap = &mut pFmo.pMbAllocMap;

    if pMbAllocMap.is_empty()
        || iMbNum <= 0
        || kiMbWidth <= 0
        || uiNumSliceGroups == 0
        || uiNumSliceGroups > MAX_SLICEGROUP_IDS
    {
        return ERR_INFO_INVALID_PARAM;
    }

    let mut i: i32 = 0;
    while i < iMbNum {
        let col = (i % kiMbWidth) as u32;
        let row = (i / kiMbWidth) as u32;
        let val = (col + ((row * uiNumSliceGroups) >> 1)) % uiNumSliceGroups;
        pMbAllocMap[i as usize] = val as u8;
        i += 1;
    }

    ERR_NONE
}

/// Internal helper allocating `pMbAllocMap` and dispatching map generation according to PPS parameters.
pub fn FmoGenerateSliceGroup(
    pFmo: Option<&mut TagFmo>,
    kpPps: Option<&SPps>,
    kiMbWidth: i32,
    kiMbHeight: i32,
) -> i32 {
    let (Some(pFmo), Some(kpPps)) = (pFmo, kpPps) else {
        return ERR_INFO_INVALID_PARAM;
    };

    let iNumMb = kiMbWidth * kiMbHeight;
    if iNumMb <= 0 {
        return ERR_INFO_INVALID_PARAM;
    }

    let bResolutionChanged = iNumMb != pFmo.iCountMbNum || kiMbWidth != pFmo.iMbWidth;
    let bAllocated = bResolutionChanged || pFmo.pMbAllocMap.len() != iNumMb as usize;

    if bAllocated {
        pFmo.pMbAllocMap = vec![0u8; iNumMb as usize];
    }

    pFmo.iCountMbNum = iNumMb;

    if kpPps.uiNumSliceGroups < 2 && iNumMb > 0 {
        if !bAllocated {
            pFmo.pMbAllocMap.fill(0);
        }
        pFmo.iMbWidth = kiMbWidth;
        pFmo.iSliceGroupCount = 1;
        pFmo.iSliceGroupType = kpPps.uiSliceGroupMapType as i32;
        return ERR_NONE;
    }

    let mut iErr: i32 = 0;

    if bResolutionChanged
        || (kpPps.uiSliceGroupMapType as i32 != pFmo.iSliceGroupType)
        || (kpPps.uiNumSliceGroups as i32 != pFmo.iSliceGroupCount)
    {
        match kpPps.uiSliceGroupMapType {
            0 => {
                iErr = FmoGenerateMbAllocMapType0(pFmo, kpPps);
            }
            1 => {
                iErr = FmoGenerateMbAllocMapType1(pFmo, kpPps, kiMbWidth);
            }
            2..=6 => {
                // Reserved for other slice group types
                iErr = ERR_INFO_UNSUPPORTED_FMOTYPE;
            }
            _ => {
                iErr = ERR_INFO_UNSUPPORTED_FMOTYPE;
            }
        }
    }

    if 0 == iErr {
        pFmo.iMbWidth = kiMbWidth;
        pFmo.iSliceGroupCount = kpPps.uiNumSliceGroups as i32;
        pFmo.iSliceGroupType = kpPps.uiSliceGroupMapType as i32;
    } else {
        pFmo.pMbAllocMap = Vec::new();
        pFmo.iCountMbNum = 0;
        pFmo.iMbWidth = 0;
    }

    iErr
}

// ============================================================================
// Public FMO API Functions
// ============================================================================

/// Initializes a Flexible Macroblock Ordering (FMO) context.
pub fn InitFmo(
    pFmo: Option<&mut TagFmo>,
    pPps: Option<&SPps>,
    kiMbWidth: i32,
    kiMbHeight: i32,
) -> i32 {
    FmoGenerateSliceGroup(pFmo, pPps, kiMbWidth, kiMbHeight)
}

/// Frees all dynamically allocated memory across the FMO context array.
///
/// `kiCnt` is the array's length; `kiCnt < kiAvail` — a count smaller than the
/// number of entries to clear — is refused.
pub fn UninitFmoList(pFmo: &mut [TagFmo], kiAvail: i32) {
    let kiCnt = pFmo.len() as i32;
    if kiAvail <= 0 || kiCnt < kiAvail {
        return;
    }

    let mut iFreeNodes: i32 = 0;
    for pIter in pFmo.iter_mut() {
        if pIter.bActiveFlag {
            pIter.pMbAllocMap = Vec::new();
            pIter.iSliceGroupCount = 0;
            pIter.iSliceGroupType = -1;
            pIter.iCountMbNum = 0;
            pIter.iMbWidth = 0;
            pIter.bActiveFlag = false;
            iFreeNodes += 1;
            if iFreeNodes >= kiAvail {
                break;
            }
        }
    }
}

/// Detects whether SPS or PPS parameter sets have changed relative to the cached FMO state.
pub fn FmoParamSetsChanged(
    pFmo: Option<&TagFmo>,
    kiCountNumMb: i32,
    kiSliceGroupType: i32,
    kiSliceGroupCount: i32,
) -> bool {
    let Some(pFmo) = pFmo else {
        return false;
    };
    !pFmo.bActiveFlag
        || (kiCountNumMb != pFmo.iCountMbNum)
        || (kiSliceGroupType != pFmo.iSliceGroupType)
        || (kiSliceGroupCount != pFmo.iSliceGroupCount)
}

/// Updates/inserts an FMO parameter unit for the active access unit.
pub fn FmoParamUpdate(
    pFmo: Option<&mut TagFmo>,
    pSps: Option<&SSps>,
    pPps: Option<&SPps>,
    pActiveFmoNum: &mut i32,
) -> i32 {
    let (Some(pFmo), Some(pSps), Some(pPps)) = (pFmo, pSps, pPps) else {
        return ERR_INFO_INVALID_PARAM;
    };

    let kuiMbWidth = pSps.iMbWidth;
    let kuiMbHeight = pSps.iMbHeight;
    let mut iRet = ERR_NONE;

    if FmoParamSetsChanged(
        Some(pFmo),
        (kuiMbWidth * kuiMbHeight) as i32,
        pPps.uiSliceGroupMapType as i32,
        pPps.uiNumSliceGroups as i32,
    ) || kuiMbWidth as i32 != pFmo.iMbWidth
    {
        iRet = InitFmo(
            Some(pFmo),
            Some(pPps),
            kuiMbWidth as i32,
            kuiMbHeight as i32,
        );
        if iRet != ERR_NONE {
            return iRet;
        }

        if !pFmo.bActiveFlag && *pActiveFmoNum < MAX_PPS_COUNT {
            *pActiveFmoNum += 1;
            pFmo.bActiveFlag = true;
        }
    }

    iRet
}

/// Converts a linear macroblock index (`kiMbXy`) to its corresponding slice group ID.
pub fn FmoMbToSliceGroup(pFmo: Option<&TagFmo>, kiMbXy: MB_XY_T) -> i32 {
    let Some(pFmo) = pFmo else {
        return -1;
    };

    let kiMbNum = pFmo.iCountMbNum;
    let kpMbMap = &pFmo.pMbAllocMap;

    if kiMbXy < 0 || kiMbXy >= kiMbNum || kpMbMap.is_empty() {
        return -1;
    }

    kpMbMap[kiMbXy as usize] as i32
}

/// Returns the next successive macroblock in raster sequence belonging to the same slice group.
pub fn FmoNextMb(pFmo: Option<&TagFmo>, kiMbXy: MB_XY_T) -> MB_XY_T {
    let Some(pFmo) = pFmo else {
        return -1;
    };

    let kiTotalMb = pFmo.iCountMbNum;
    let kpMbMap = &pFmo.pMbAllocMap;
    if kpMbMap.is_empty() {
        return -1;
    }

    let iGroup = FmoMbToSliceGroup(Some(pFmo), kiMbXy);
    if iGroup < 0 {
        return -1;
    }
    let kuiSliceGroupIdc = iGroup as u8;

    let mut iNextMb: MB_XY_T = kiMbXy;
    loop {
        iNextMb += 1;
        if iNextMb >= kiTotalMb {
            iNextMb = -1;
            break;
        }
        if kpMbMap[iNextMb as usize] == kuiSliceGroupIdc {
            break;
        }
    }

    iNextMb
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::parameter_sets::{SPps, SSps};

    #[test]
    fn test_fmo_default_and_types() {
        let fmo = TagFmo::default();
        assert!(fmo.pMbAllocMap.is_empty());
        assert_eq!(fmo.iCountMbNum, 0);
        assert_eq!(fmo.iSliceGroupCount, 0);
        assert_eq!(fmo.iSliceGroupType, -1);
        assert!(!fmo.bActiveFlag);
    }

    #[test]
    fn test_fmo_single_slice_group() {
        let mut fmo = TagFmo::default();
        let mut pps = SPps::default();
        pps.uiNumSliceGroups = 1;

        let ret = InitFmo(Some(&mut fmo), Some(&pps), 4, 4);
        assert_eq!(ret, ERR_NONE);
        assert_eq!(fmo.iCountMbNum, 16);
        assert_eq!(fmo.iSliceGroupCount, 1);
        assert_eq!(fmo.iSliceGroupType, pps.uiSliceGroupMapType as i32);
        assert!(!fmo.pMbAllocMap.is_empty());

        // Subsequent slices using the same single-slice-group PPS must not look "changed"
        // once `FmoParamUpdate` marks the FMO slot active.
        let mut fmo2 = TagFmo::default();
        let mut sps = SSps::default();
        sps.iMbWidth = 4;
        sps.iMbHeight = 4;
        let mut active_num = 0;
        assert_eq!(
            FmoParamUpdate(Some(&mut fmo2), Some(&sps), Some(&pps), &mut active_num),
            ERR_NONE
        );
        assert_eq!(active_num, 1);
        assert!(fmo2.bActiveFlag);
        assert!(!FmoParamSetsChanged(
            Some(&fmo2),
            16,
            pps.uiSliceGroupMapType as i32,
            pps.uiNumSliceGroups as i32,
        ));

        for i in 0..16 {
            assert_eq!(FmoMbToSliceGroup(Some(&fmo), i), 0);
        }
        assert_eq!(FmoNextMb(Some(&fmo), 0), 1);
        assert_eq!(FmoNextMb(Some(&fmo), 14), 15);
        assert_eq!(FmoNextMb(Some(&fmo), 15), -1);

        let mut fmo_list = [fmo];
        fmo_list[0].bActiveFlag = true;
        UninitFmoList(&mut fmo_list, 1);
        assert!(fmo_list[0].pMbAllocMap.is_empty());
        assert!(!fmo_list[0].bActiveFlag);
    }

    #[test]
    fn test_fmo_type0_interleaved() {
        let mut fmo = TagFmo::default();
        let mut pps = SPps::default();
        pps.uiNumSliceGroups = 2;
        pps.uiSliceGroupMapType = 0;
        pps.uiRunLength[0] = 3;
        pps.uiRunLength[1] = 2;

        let ret = InitFmo(Some(&mut fmo), Some(&pps), 5, 2);
        assert_eq!(ret, ERR_NONE);
        assert_eq!(fmo.iCountMbNum, 10);
        assert_eq!(fmo.iSliceGroupCount, 2);
        assert_eq!(fmo.iSliceGroupType, 0);

        // Pattern: 3 in group 0, 2 in group 1, 3 in group 0, 2 in group 1
        // Indices: 0,1,2 -> 0; 3,4 -> 1; 5,6,7 -> 0; 8,9 -> 1
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 0), 0);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 1), 0);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 2), 0);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 3), 1);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 4), 1);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 5), 0);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 6), 0);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 7), 0);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 8), 1);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 9), 1);

        // Traversal for group 0
        assert_eq!(FmoNextMb(Some(&fmo), 0), 1);
        assert_eq!(FmoNextMb(Some(&fmo), 2), 5);
        assert_eq!(FmoNextMb(Some(&fmo), 7), -1);

        // Traversal for group 1
        assert_eq!(FmoNextMb(Some(&fmo), 3), 4);
        assert_eq!(FmoNextMb(Some(&fmo), 4), 8);
        assert_eq!(FmoNextMb(Some(&fmo), 8), 9);
        assert_eq!(FmoNextMb(Some(&fmo), 9), -1);

        let mut fmo_list = [fmo];
        fmo_list[0].bActiveFlag = true;
        UninitFmoList(&mut fmo_list, 1);
    }

    #[test]
    fn test_fmo_type1_dispersed() {
        let mut fmo = TagFmo::default();
        let mut pps = SPps::default();
        pps.uiNumSliceGroups = 2;
        pps.uiSliceGroupMapType = 1;

        let ret = InitFmo(Some(&mut fmo), Some(&pps), 4, 4);
        assert_eq!(ret, ERR_NONE);
        assert_eq!(fmo.iCountMbNum, 16);
        assert_eq!(fmo.iSliceGroupCount, 2);
        assert_eq!(fmo.iSliceGroupType, 1);

        // Checkerboard grid 4x4:
        // Row 0: 0, 1, 0, 1
        // Row 1: 1, 0, 1, 0
        // Row 2: 0, 1, 0, 1
        // Row 3: 1, 0, 1, 0
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 0), 0);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 1), 1);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 2), 0);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 3), 1);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 4), 1);
        assert_eq!(FmoMbToSliceGroup(Some(&fmo), 5), 0);

        assert_eq!(FmoNextMb(Some(&fmo), 0), 2);
        assert_eq!(FmoNextMb(Some(&fmo), 1), 3);
        assert_eq!(FmoNextMb(Some(&fmo), 3), 4);

        let mut fmo_list = [fmo];
        fmo_list[0].bActiveFlag = true;
        UninitFmoList(&mut fmo_list, 1);
    }

    #[test]
    fn test_fmo_param_update() {
        let mut fmo = TagFmo::default();
        let mut sps = SSps::default();
        sps.iMbWidth = 4;
        sps.iMbHeight = 4;
        let mut pps = SPps::default();
        pps.uiNumSliceGroups = 2;
        pps.uiSliceGroupMapType = 1;
        let mut active_fmo_num: i32 = 0;

        let ret = FmoParamUpdate(Some(&mut fmo), Some(&sps), Some(&pps), &mut active_fmo_num);
        assert_eq!(ret, ERR_NONE);
        assert_eq!(active_fmo_num, 1);
        assert!(fmo.bActiveFlag);

        let mut fmo_list = [fmo];
        UninitFmoList(&mut fmo_list, 1);
    }

    #[test]
    fn test_fmo_security_rejects_oversized_and_zero_run_length() {
        // C++ test: DecoderFmoSecurityTest.RejectsOversizedRunLengthBeforeIndexWrap
        let mut fmo = TagFmo::default();
        let mut pps = SPps::default();
        pps.uiNumSliceGroups = 2;
        pps.uiSliceGroupMapType = 0;
        pps.uiRunLength[0] = 0xffffffff;
        pps.uiRunLength[1] = 1;

        let ret = InitFmo(Some(&mut fmo), Some(&pps), 120, 68);
        assert_ne!(ret, ERR_NONE);
        assert_eq!(ret, ERR_INFO_INVALID_PARAM);
        assert!(fmo.pMbAllocMap.is_empty());
        assert_eq!(fmo.iCountMbNum, 0);

        // Test zero run length
        pps.uiRunLength[0] = 0;
        pps.uiRunLength[1] = 1;
        let ret = InitFmo(Some(&mut fmo), Some(&pps), 120, 68);
        assert_ne!(ret, ERR_NONE);
        assert_eq!(ret, ERR_INFO_INVALID_PARAM);
        assert!(fmo.pMbAllocMap.is_empty());
        assert_eq!(fmo.iCountMbNum, 0);

        // Test run length > iMbNum
        pps.uiRunLength[0] = 120 * 68 + 1;
        pps.uiRunLength[1] = 1;
        let ret = InitFmo(Some(&mut fmo), Some(&pps), 120, 68);
        assert_ne!(ret, ERR_NONE);
        assert_eq!(ret, ERR_INFO_INVALID_PARAM);
        assert!(fmo.pMbAllocMap.is_empty());
        assert_eq!(fmo.iCountMbNum, 0);
    }

    #[test]
    fn test_fmo_type1_regenerates_on_same_mb_count_aspect_swap_and_clears_on_invalid_type() {
        let mut fmo = TagFmo::default();
        let mut pps = SPps::default();
        pps.uiNumSliceGroups = 3;
        pps.uiSliceGroupMapType = 1;

        assert_eq!(InitFmo(Some(&mut fmo), Some(&pps), 4, 2), ERR_NONE);
        let map_4x2 = fmo.pMbAllocMap.clone();

        // Same MB count (8), different width (4x2 -> 2x4): Type 1 dispersed map must regenerate.
        assert_eq!(InitFmo(Some(&mut fmo), Some(&pps), 2, 4), ERR_NONE);
        assert_ne!(fmo.pMbAllocMap, map_4x2);
        assert_eq!(fmo.iMbWidth, 2);

        // Out-of-range slice group map type (>= 7) must clear the map just like 2..=6.
        pps.uiSliceGroupMapType = 7;
        assert_eq!(
            InitFmo(Some(&mut fmo), Some(&pps), 2, 4),
            ERR_INFO_UNSUPPORTED_FMOTYPE
        );
        assert!(fmo.pMbAllocMap.is_empty());
        assert_eq!(fmo.iCountMbNum, 0);
        assert_eq!(fmo.iMbWidth, 0);
    }
}
