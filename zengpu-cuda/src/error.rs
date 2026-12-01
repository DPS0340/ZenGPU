use std::ffi::{CStr, c_char};
use std::ptr;

use zengpu_hal::{GpuError, MemoryUsage, Result as HalResult};

use crate::sys::{self, CUresult};

pub(crate) fn cu(code: CUresult) -> HalResult<()> {
    let name = || {
        let mut name: *const c_char = ptr::null();
        // SAFETY: on success the driver hands back a static NUL-terminated string.
        if unsafe { sys::cuGetErrorName(code, &mut name) } == sys::CUDA_SUCCESS && !name.is_null() {
            unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        } else {
            format!("error {code}")
        }
    };
    Err(match code {
        sys::CUDA_SUCCESS => return Ok(()),
        sys::CUDA_ERROR_OUT_OF_MEMORY => GpuError::OutOfMemory(MemoryUsage::GpuOnly),
        sys::CUDA_ERROR_CONTEXT_IS_DESTROYED | sys::CUDA_ERROR_DEINITIALIZED => {
            GpuError::DeviceLost
        }
        sys::CUDA_ERROR_NO_DEVICE => GpuError::Backend("cuda: no device found".into()),
        sys::CUDA_ERROR_INVALID_DEVICE => GpuError::Backend("cuda: invalid device ordinal".into()),
        sys::CUDA_ERROR_LAUNCH_FAILED
        | sys::CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES
        | sys::CUDA_ERROR_LAUNCH_TIMEOUT
        | sys::CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE => {
            GpuError::Dispatch(format!("cuda: kernel launch error ({})", name()))
        }
        sys::CUDA_ERROR_INVALID_PTX
        | sys::CUDA_ERROR_NO_BINARY_FOR_GPU
        | sys::CUDA_ERROR_UNSUPPORTED_PTX_VERSION
        | sys::CUDA_ERROR_INVALID_SOURCE => {
            GpuError::ShaderCompile(format!("cuda: PTX/module error ({})", name()))
        }
        _ => GpuError::Backend(format!("cuda: {}", name())),
    })
}
