//! CUDA Driver API declarations, only what this backend calls. Names follow `cuda.h`.

#![allow(non_camel_case_types, non_snake_case)]

use std::ffi::{c_char, c_void};

pub(crate) type CUresult = u32;
pub(crate) type CUdevice = i32;
pub(crate) type CUdeviceptr = u64;
pub(crate) type CUcontext = *mut c_void;
pub(crate) type CUmodule = *mut c_void;
pub(crate) type CUfunction = *mut c_void;
pub(crate) type CUstream = *mut c_void;
pub(crate) type CUevent = *mut c_void;
pub(crate) type CUgraph = *mut c_void;
pub(crate) type CUgraphNode = *mut c_void;
pub(crate) type CUgraphExec = *mut c_void;

pub(crate) const CUDA_SUCCESS: CUresult = 0;
pub(crate) const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
pub(crate) const CUDA_ERROR_DEINITIALIZED: CUresult = 4;
pub(crate) const CUDA_ERROR_NO_DEVICE: CUresult = 100;
pub(crate) const CUDA_ERROR_INVALID_DEVICE: CUresult = 101;
pub(crate) const CUDA_ERROR_NO_BINARY_FOR_GPU: CUresult = 209;
pub(crate) const CUDA_ERROR_INVALID_PTX: CUresult = 218;
pub(crate) const CUDA_ERROR_UNSUPPORTED_PTX_VERSION: CUresult = 222;
pub(crate) const CUDA_ERROR_INVALID_SOURCE: CUresult = 300;
pub(crate) const CUDA_ERROR_NOT_READY: CUresult = 600;
pub(crate) const CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: CUresult = 701;
pub(crate) const CUDA_ERROR_LAUNCH_TIMEOUT: CUresult = 702;
pub(crate) const CUDA_ERROR_CONTEXT_IS_DESTROYED: CUresult = 709;
pub(crate) const CUDA_ERROR_LAUNCH_FAILED: CUresult = 719;
pub(crate) const CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE: CUresult = 720;

pub(crate) const CU_CTX_SCHED_SPIN: u32 = 1;
pub(crate) const CU_CTX_SCHED_YIELD: u32 = 2;
pub(crate) const CU_CTX_SCHED_BLOCKING_SYNC: u32 = 4;
pub(crate) const CU_STREAM_NON_BLOCKING: u32 = 1;
pub(crate) const CU_EVENT_DISABLE_TIMING: u32 = 2;
pub(crate) const CU_MEMORYTYPE_DEVICE: u32 = 2;

pub(crate) const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: u32 = 1;
pub(crate) const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: u32 = 8;
pub(crate) const CU_DEVICE_ATTRIBUTE_WARP_SIZE: u32 = 10;
pub(crate) const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: u32 = 16;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: u32 = 75;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: u32 = 76;

/// Version 1 layout, taken by the unversioned graph kernel node entry points.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CUDA_KERNEL_NODE_PARAMS {
    pub func: CUfunction,
    pub gridDimX: u32,
    pub gridDimY: u32,
    pub gridDimZ: u32,
    pub blockDimX: u32,
    pub blockDimY: u32,
    pub blockDimZ: u32,
    pub sharedMemBytes: u32,
    pub kernelParams: *mut *mut c_void,
    pub extra: *mut *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CUDA_MEMCPY3D {
    pub srcXInBytes: usize,
    pub srcY: usize,
    pub srcZ: usize,
    pub srcLOD: usize,
    pub srcMemoryType: u32,
    pub srcHost: *const c_void,
    pub srcDevice: CUdeviceptr,
    pub srcArray: *mut c_void,
    pub reserved0: *mut c_void,
    pub srcPitch: usize,
    pub srcHeight: usize,
    pub dstXInBytes: usize,
    pub dstY: usize,
    pub dstZ: usize,
    pub dstLOD: usize,
    pub dstMemoryType: u32,
    pub dstHost: *mut c_void,
    pub dstDevice: CUdeviceptr,
    pub dstArray: *mut c_void,
    pub reserved1: *mut c_void,
    pub dstPitch: usize,
    pub dstHeight: usize,
    pub WidthInBytes: usize,
    pub Height: usize,
    pub Depth: usize,
}

#[link(name = "cuda")]
unsafe extern "C" {
    pub(crate) fn cuInit(flags: u32) -> CUresult;
    pub(crate) fn cuDriverGetVersion(version: *mut i32) -> CUresult;
    pub(crate) fn cuGetErrorName(error: CUresult, name: *mut *const c_char) -> CUresult;

    pub(crate) fn cuDeviceGetCount(count: *mut i32) -> CUresult;
    pub(crate) fn cuDeviceGet(device: *mut CUdevice, ordinal: i32) -> CUresult;
    pub(crate) fn cuDeviceGetName(name: *mut c_char, len: i32, dev: CUdevice) -> CUresult;
    pub(crate) fn cuDeviceGetAttribute(value: *mut i32, attrib: u32, dev: CUdevice) -> CUresult;

    pub(crate) fn cuCtxCreate_v2(ctx: *mut CUcontext, flags: u32, dev: CUdevice) -> CUresult;
    pub(crate) fn cuCtxDestroy_v2(ctx: CUcontext) -> CUresult;
    pub(crate) fn cuCtxGetCurrent(ctx: *mut CUcontext) -> CUresult;
    pub(crate) fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
    pub(crate) fn cuCtxGetDevice(device: *mut CUdevice) -> CUresult;

    pub(crate) fn cuStreamCreate(stream: *mut CUstream, flags: u32) -> CUresult;
    pub(crate) fn cuStreamDestroy_v2(stream: CUstream) -> CUresult;
    pub(crate) fn cuStreamSynchronize(stream: CUstream) -> CUresult;
    pub(crate) fn cuStreamWaitEvent(stream: CUstream, event: CUevent, flags: u32) -> CUresult;

    pub(crate) fn cuEventCreate(event: *mut CUevent, flags: u32) -> CUresult;
    pub(crate) fn cuEventDestroy_v2(event: CUevent) -> CUresult;
    pub(crate) fn cuEventQuery(event: CUevent) -> CUresult;
    pub(crate) fn cuEventRecord(event: CUevent, stream: CUstream) -> CUresult;

    pub(crate) fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
    pub(crate) fn cuMemAllocManaged(
        dptr: *mut CUdeviceptr,
        bytesize: usize,
        flags: u32,
    ) -> CUresult;
    pub(crate) fn cuMemAdvise(
        dptr: CUdeviceptr,
        count: usize,
        advice: u32,
        device: CUdevice,
    ) -> CUresult;
    pub(crate) fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
    pub(crate) fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
    pub(crate) fn cuMemHostAlloc(pp: *mut *mut c_void, bytesize: usize, flags: u32) -> CUresult;
    pub(crate) fn cuMemFreeHost(p: *mut c_void) -> CUresult;
    pub(crate) fn cuMemcpyHtoDAsync_v2(
        dst: CUdeviceptr,
        src: *const c_void,
        bytes: usize,
        stream: CUstream,
    ) -> CUresult;
    pub(crate) fn cuMemcpyDtoHAsync_v2(
        dst: *mut c_void,
        src: CUdeviceptr,
        bytes: usize,
        stream: CUstream,
    ) -> CUresult;
    pub(crate) fn cuMemcpyDtoDAsync_v2(
        dst: CUdeviceptr,
        src: CUdeviceptr,
        bytes: usize,
        stream: CUstream,
    ) -> CUresult;

    pub(crate) fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
    pub(crate) fn cuModuleUnload(module: CUmodule) -> CUresult;
    pub(crate) fn cuModuleGetFunction(
        func: *mut CUfunction,
        module: CUmodule,
        name: *const c_char,
    ) -> CUresult;
    pub(crate) fn cuLaunchKernel(
        func: CUfunction,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared_bytes: u32,
        stream: CUstream,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult;

    pub(crate) fn cuGraphCreate(graph: *mut CUgraph, flags: u32) -> CUresult;
    pub(crate) fn cuGraphDestroy(graph: CUgraph) -> CUresult;
    pub(crate) fn cuGraphAddKernelNode(
        node: *mut CUgraphNode,
        graph: CUgraph,
        deps: *const CUgraphNode,
        dep_count: usize,
        params: *const CUDA_KERNEL_NODE_PARAMS,
    ) -> CUresult;
    pub(crate) fn cuGraphAddMemcpyNode(
        node: *mut CUgraphNode,
        graph: CUgraph,
        deps: *const CUgraphNode,
        dep_count: usize,
        copy: *const CUDA_MEMCPY3D,
        ctx: CUcontext,
    ) -> CUresult;
    pub(crate) fn cuGraphInstantiate_v2(
        exec: *mut CUgraphExec,
        graph: CUgraph,
        error_node: *mut CUgraphNode,
        log: *mut c_char,
        log_size: usize,
    ) -> CUresult;
    pub(crate) fn cuGraphLaunch(exec: CUgraphExec, stream: CUstream) -> CUresult;
    pub(crate) fn cuGraphExecDestroy(exec: CUgraphExec) -> CUresult;
    pub(crate) fn cuGraphExecKernelNodeSetParams(
        exec: CUgraphExec,
        node: CUgraphNode,
        params: *const CUDA_KERNEL_NODE_PARAMS,
    ) -> CUresult;
    pub(crate) fn cuGraphExecMemcpyNodeSetParams(
        exec: CUgraphExec,
        node: CUgraphNode,
        copy: *const CUDA_MEMCPY3D,
        ctx: CUcontext,
    ) -> CUresult;
}
