// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! Minimal `dlopen` loader for comparing against an external C++ `libopenh264`
//! shared library in benchmarks (`benches/encode_bench.rs`) and SHA-1 regeneration
//! (`tests/encoder_output_sha1_test.rs`).

#![cfg(unix)]

use openh264rs::api::codec_api::{
    CM_RESULT_SUCCESS, ENCODER_OPTION, OpenH264Version, SEncParamBase, SEncParamExt, SFrameBSInfo,
    SSourcePicture,
};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::ptr;

/// Itanium-ABI vtable layout of C++ `ISVCEncoder`: nine pure-virtual methods in slots
/// 0..8 in declaration order, with the virtual destructor declared last.
#[repr(C)]
struct CppISVCEncoderVtbl {
    initialize: unsafe extern "C" fn(*mut CppISVCEncoder, *const SEncParamBase) -> i32,
    initialize_ext: unsafe extern "C" fn(*mut CppISVCEncoder, *const SEncParamExt) -> i32,
    get_default_params: unsafe extern "C" fn(*mut CppISVCEncoder, *mut SEncParamExt) -> i32,
    uninitialize: unsafe extern "C" fn(*mut CppISVCEncoder) -> i32,
    encode_frame:
        unsafe extern "C" fn(*mut CppISVCEncoder, *const SSourcePicture, *mut SFrameBSInfo) -> i32,
    encode_parameter_sets: unsafe extern "C" fn(*mut CppISVCEncoder, *mut SFrameBSInfo) -> i32,
    force_intra_frame: unsafe extern "C" fn(*mut CppISVCEncoder, u8, i32) -> i32,
    set_option: unsafe extern "C" fn(*mut CppISVCEncoder, i32, *mut c_void) -> i32,
    get_option: unsafe extern "C" fn(*mut CppISVCEncoder, i32, *mut c_void) -> i32,
}

#[repr(C)]
struct CppISVCEncoder {
    lp_vtbl: *const CppISVCEncoderVtbl,
}

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;
#[cfg(target_vendor = "apple")]
const RTLD_LOCAL: c_int = 4;
#[cfg(not(target_vendor = "apple"))]
const RTLD_LOCAL: c_int = 0;
#[cfg(target_os = "linux")]
const RTLD_DEEPBIND: c_int = 8;
#[cfg(not(target_os = "linux"))]
const RTLD_DEEPBIND: c_int = 0;

type CreateEncoderFn = unsafe extern "C" fn(*mut *mut CppISVCEncoder) -> c_int;
type DestroyEncoderFn = unsafe extern "C" fn(*mut CppISVCEncoder);
type GetCodecVersionExFn = unsafe extern "C" fn(*mut OpenH264Version);

pub struct CppEncoderLib {
    handle: *mut c_void,
    create: CreateEncoderFn,
    destroy: DestroyEncoderFn,
}

impl CppEncoderLib {
    pub fn load(path: &Path) -> Self {
        let path_str = path.to_str().expect("C++ library path is not valid UTF-8");
        let c_path = CString::new(path_str).expect("C++ library path contains interior NUL");
        let create_sym = CString::new("WelsCreateSVCEncoder").unwrap();
        let destroy_sym = CString::new("WelsDestroySVCEncoder").unwrap();
        let version_sym = CString::new("WelsGetCodecVersionEx").unwrap();

        unsafe {
            let last_dlerror = || -> String {
                let err = dlerror();
                if err.is_null() {
                    "unknown dlerror".to_string()
                } else {
                    CStr::from_ptr(err).to_string_lossy().into_owned()
                }
            };

            let _ = dlerror();
            let handle = dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
            assert!(
                !handle.is_null(),
                "dlopen failed for {}: {}",
                path.display(),
                last_dlerror()
            );

            let _ = dlerror();
            let create_ptr = dlsym(handle, create_sym.as_ptr());
            assert!(
                !create_ptr.is_null(),
                "dlsym(WelsCreateSVCEncoder) failed for {}: {}",
                path.display(),
                last_dlerror()
            );

            let _ = dlerror();
            let destroy_ptr = dlsym(handle, destroy_sym.as_ptr());
            assert!(
                !destroy_ptr.is_null(),
                "dlsym(WelsDestroySVCEncoder) failed for {}: {}",
                path.display(),
                last_dlerror()
            );

            let _ = dlerror();
            let version_ptr = dlsym(handle, version_sym.as_ptr());
            assert!(
                !version_ptr.is_null(),
                "dlsym(WelsGetCodecVersionEx) failed for {}: {}",
                path.display(),
                last_dlerror()
            );

            let get_version = std::mem::transmute::<*mut c_void, GetCodecVersionExFn>(version_ptr);
            let mut ver = OpenH264Version::default();
            get_version(&mut ver);
            assert!(
                (ver.uMajor, ver.uMinor) >= (2, 6),
                "C++ OpenH264 library {} is {}.{}.{}, but SFrameBSInfo/SLayerBSInfo ABI requires >= 2.6.0",
                path.display(),
                ver.uMajor,
                ver.uMinor,
                ver.uRevision
            );

            Self {
                handle,
                create: std::mem::transmute::<*mut c_void, CreateEncoderFn>(create_ptr),
                destroy: std::mem::transmute::<*mut c_void, DestroyEncoderFn>(destroy_ptr),
            }
        }
    }

    pub fn create_encoder(&self) -> CppEncoder<'_> {
        let mut raw: *mut CppISVCEncoder = ptr::null_mut();
        unsafe {
            assert_eq!((self.create)(&mut raw), CM_RESULT_SUCCESS);
        }
        assert!(!raw.is_null());
        CppEncoder { lib: self, raw }
    }
}

impl Drop for CppEncoderLib {
    fn drop(&mut self) {
        unsafe {
            let _ = dlclose(self.handle);
        }
    }
}

pub struct CppEncoder<'lib> {
    lib: &'lib CppEncoderLib,
    raw: *mut CppISVCEncoder,
}

impl CppEncoder<'_> {
    #[inline]
    fn vtbl(&self) -> &CppISVCEncoderVtbl {
        unsafe { &*(*self.raw).lp_vtbl }
    }

    pub fn get_default_params(&mut self, param: &mut SEncParamExt) -> i32 {
        unsafe { (self.vtbl().get_default_params)(self.raw, param) }
    }

    pub fn initialize(&mut self, param: &SEncParamBase) -> i32 {
        unsafe { (self.vtbl().initialize)(self.raw, param) }
    }

    pub fn initialize_ext(&mut self, param: &SEncParamExt) -> i32 {
        unsafe { (self.vtbl().initialize_ext)(self.raw, param) }
    }

    pub fn uninitialize(&mut self) -> i32 {
        unsafe { (self.vtbl().uninitialize)(self.raw) }
    }

    pub unsafe fn encode_frame(&mut self, src: &SSourcePicture, bs: &mut SFrameBSInfo) -> i32 {
        unsafe { (self.vtbl().encode_frame)(self.raw, src, bs) }
    }

    pub unsafe fn set_option(&mut self, opt: ENCODER_OPTION, val: *mut c_void) -> i32 {
        unsafe { (self.vtbl().set_option)(self.raw, opt as i32, val) }
    }
}

impl Drop for CppEncoder<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.lib.destroy)(self.raw);
        }
    }
}
