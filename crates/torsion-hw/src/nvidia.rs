//! NVIDIA GPU detection through the driver libraries, loaded at runtime.
//!
//! The CUDA driver API (`nvcuda.dll` / `libcuda.so.1`) provides the device list
//! and static properties; NVML (`nvml.dll` / `libnvidia-ml.so.1`) optionally adds
//! free VRAM, PCIe link and driver version. No CUDA toolkit is needed.

use crate::profile::{GpuBackend, GpuInfo, HwError, NvidiaApi};
use libloading::{Library, Symbol};
use std::ffi::{CStr, c_char, c_int, c_uint};

/// Detects GPUs through the installed NVIDIA driver.
pub struct DriverNvidia;

type CuResult = i32; // CUresult
type CuDevice = c_int; // CUdevice

const CUDA_SUCCESS: CuResult = 0;
const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
const ATTR_MEMORY_CLOCK_RATE: c_int = 36;
const ATTR_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
const ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 76;

const NVML_SUCCESS: c_int = 0;
const NVML_CLOCK_MEM: c_int = 2;

type NvmlDevice = *mut std::ffi::c_void;

#[repr(C)]
#[derive(Default)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

/// Opens the CUDA driver library. On Windows only System32 is searched, so a
/// planted `nvcuda.dll` in the current directory, the application directory or
/// PATH is never loaded.
#[cfg(windows)]
fn load_cuda() -> Option<Library> {
    use libloading::os::windows::{LOAD_LIBRARY_SEARCH_SYSTEM32, Library as WinLibrary};
    // SAFETY: loading the NVIDIA driver library runs its initialisers; it is
    // resolved from System32 only.
    unsafe { WinLibrary::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32).ok() }
        .map(Library::from)
}

#[cfg(not(windows))]
fn load_cuda() -> Option<Library> {
    let names: &[&str] = if cfg!(target_os = "linux") {
        &["libcuda.so.1", "libcuda.so"]
    } else {
        &[]
    };
    load_first(names)
}

fn nvml_candidates() -> Vec<String> {
    if cfg!(windows) {
        let mut v = Vec::new();
        if let Ok(root) = std::env::var("SystemRoot") {
            v.push(format!("{root}\\System32\\nvml.dll"));
        }
        v.push("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll".to_string());
        v
    } else if cfg!(target_os = "linux") {
        vec!["libnvidia-ml.so.1".to_string()]
    } else {
        Vec::new()
    }
}

fn load_first<S: AsRef<std::ffi::OsStr>>(names: &[S]) -> Option<Library> {
    names.iter().find_map(|n| {
        // SAFETY: loading the NVIDIA driver libraries runs their initialisers;
        // these are the system's own driver libraries.
        unsafe { Library::new(n.as_ref()).ok() }
    })
}

fn sym<'a, T>(lib: &'a Library, name: &str) -> Result<Symbol<'a, T>, HwError> {
    // SAFETY: callers pick `T` to match the documented C signature of `name`.
    unsafe { lib.get::<T>(name.as_bytes()) }
        .map_err(|e| HwError::Driver(format!("missing driver symbol {name}: {e}")))
}

const CUDA_ERROR_NO_DEVICE: CuResult = 100;

/// CUDA driver result as text: the common codes by name, others by number.
fn cu_error_text(code: CuResult) -> String {
    match code {
        2 => "CUDA_ERROR_OUT_OF_MEMORY".to_string(),
        3 => "CUDA_ERROR_NOT_INITIALIZED".to_string(),
        35 => "CUDA_ERROR_INSUFFICIENT_DRIVER".to_string(),
        100 => "CUDA_ERROR_NO_DEVICE".to_string(),
        999 => "CUDA_ERROR_UNKNOWN".to_string(),
        other => format!("CUresult {other}"),
    }
}

fn cu_message(code: CuResult, what: &str) -> Result<(), String> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("{what} failed with {}", cu_error_text(code)))
    }
}

fn cu_check(code: CuResult, what: &str) -> Result<(), HwError> {
    cu_message(code, what).map_err(HwError::Driver)
}

fn buf_to_string(buf: &[c_char]) -> String {
    // SAFETY: callers zero-initialise the buffer and pass at most `len - 1` bytes
    // of capacity to the driver, so the final byte is always NUL and the string
    // is terminated within the buffer.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// Loaded NVML with its shutdown tied to drop. Function lookups borrow `lib`,
/// so the library outlives every pointer used from it.
struct Nvml {
    lib: Library,
}

impl Nvml {
    fn load() -> Option<Nvml> {
        let lib = load_first(&nvml_candidates())?;
        {
            let init: Symbol<unsafe extern "C" fn() -> c_int> = sym(&lib, "nvmlInit_v2").ok()?;
            // SAFETY: nvmlInit_v2 takes no arguments.
            if unsafe { init() } != NVML_SUCCESS {
                return None;
            }
        }
        // Built only after a successful init, so `Drop` never shuts down an
        // NVML that this value did not initialise (init is refcounted).
        Some(Nvml { lib })
    }

    fn driver_version(&self) -> Option<String> {
        let f: Symbol<unsafe extern "C" fn(*mut c_char, c_uint) -> c_int> =
            sym(&self.lib, "nvmlSystemGetDriverVersion").ok()?;
        let mut buf = [0 as c_char; 96];
        // SAFETY: buffer is valid for the given length.
        // One byte is held back so the string is always NUL-terminated.
        let rc = unsafe { f(buf.as_mut_ptr(), (buf.len() - 1) as c_uint) };
        (rc == NVML_SUCCESS).then(|| buf_to_string(&buf))
    }

    fn handle(&self, bus_id: &CStr) -> Option<NvmlDevice> {
        let f: Symbol<unsafe extern "C" fn(*const c_char, *mut NvmlDevice) -> c_int> =
            sym(&self.lib, "nvmlDeviceGetHandleByPciBusId_v2").ok()?;
        let mut dev: NvmlDevice = std::ptr::null_mut();
        // SAFETY: bus_id is NUL-terminated; dev is a valid out-pointer.
        let rc = unsafe { f(bus_id.as_ptr(), &mut dev) };
        (rc == NVML_SUCCESS && !dev.is_null()).then_some(dev)
    }

    fn free_memory(&self, dev: NvmlDevice) -> Option<u64> {
        let f: Symbol<unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> c_int> =
            sym(&self.lib, "nvmlDeviceGetMemoryInfo").ok()?;
        let mut m = NvmlMemory::default();
        // SAFETY: dev came from NVML; m matches nvmlMemory_t.
        let rc = unsafe { f(dev, &mut m) };
        (rc == NVML_SUCCESS).then_some(m.free)
    }

    fn uint_query(&self, name: &str, dev: NvmlDevice) -> Option<u32> {
        let f: Symbol<unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int> =
            sym(&self.lib, name).ok()?;
        let mut v: c_uint = 0;
        // SAFETY: dev came from NVML; v is a valid out-pointer.
        let rc = unsafe { f(dev, &mut v) };
        (rc == NVML_SUCCESS).then_some(v)
    }

    fn max_mem_clock_mhz(&self, dev: NvmlDevice) -> Option<u32> {
        let f: Symbol<unsafe extern "C" fn(NvmlDevice, c_int, *mut c_uint) -> c_int> =
            sym(&self.lib, "nvmlDeviceGetMaxClockInfo").ok()?;
        let mut v: c_uint = 0;
        // SAFETY: dev came from NVML; v is a valid out-pointer.
        let rc = unsafe { f(dev, NVML_CLOCK_MEM, &mut v) };
        (rc == NVML_SUCCESS).then_some(v)
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        if let Ok(f) = sym::<unsafe extern "C" fn() -> c_int>(&self.lib, "nvmlShutdown") {
            // SAFETY: matches the successful nvmlInit_v2 in `load`.
            unsafe { f() };
        }
    }
}

type CuInitFn = unsafe extern "C" fn(c_uint) -> CuResult;
type CuVersionFn = unsafe extern "C" fn(*mut c_int) -> CuResult;
type CuCountFn = unsafe extern "C" fn(*mut c_int) -> CuResult;
type CuGetFn = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type CuNameFn = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
type CuMemFn = unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult;
type CuAttrFn = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type CuBusFn = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;

/// The driver entry points used to describe one device. The symbols borrow the
/// library, so it stays loaded for as long as they can be called.
struct DeviceApi<'a> {
    get: Symbol<'a, CuGetFn>,
    name: Symbol<'a, CuNameFn>,
    mem: Symbol<'a, CuMemFn>,
    attr: Symbol<'a, CuAttrFn>,
    bus: Symbol<'a, CuBusFn>,
}

impl DeviceApi<'_> {
    fn attribute(&self, dev: CuDevice, id: c_int, what: &str) -> Result<u32, String> {
        let mut v: c_int = 0;
        // SAFETY: `v` is a valid out-pointer and `dev` came from cuDeviceGet.
        let rc = unsafe { (self.attr)(&mut v, id, dev) };
        cu_message(rc, &format!("cuDeviceGetAttribute({what})"))?;
        Ok(v.max(0) as u32)
    }

    /// Reads the static properties of device `index`; NVML adds the rest.
    fn describe(
        &self,
        index: c_int,
        nvml: Option<&Nvml>,
        driver_version: &str,
    ) -> Result<GpuInfo, String> {
        let mut dev: CuDevice = 0;
        // SAFETY: `dev` is a valid out-pointer; `index` is below the device count.
        cu_message(unsafe { (self.get)(&mut dev, index) }, "cuDeviceGet")?;

        let mut name_buf = [0 as c_char; 256];
        // SAFETY: the buffer is valid for the length passed, with one byte held
        // back so it stays NUL-terminated.
        let rc = unsafe { (self.name)(name_buf.as_mut_ptr(), name_buf.len() as c_int - 1, dev) };
        cu_message(rc, "cuDeviceGetName")?;
        let mut total: usize = 0;
        // SAFETY: `total` is a valid out-pointer and `dev` is a valid device.
        cu_message(
            unsafe { (self.mem)(&mut total, dev) },
            "cuDeviceTotalMem_v2",
        )?;

        let sm_count = self.attribute(dev, ATTR_MULTIPROCESSOR_COUNT, "multiprocessor count")?;
        let mut mem_clock_khz = self.attribute(dev, ATTR_MEMORY_CLOCK_RATE, "memory clock")?;
        let bus_width = self.attribute(dev, ATTR_GLOBAL_MEMORY_BUS_WIDTH, "memory bus width")?;
        let cc_major = self.attribute(
            dev,
            ATTR_COMPUTE_CAPABILITY_MAJOR,
            "compute capability major",
        )?;
        let cc_minor = self.attribute(
            dev,
            ATTR_COMPUTE_CAPABILITY_MINOR,
            "compute capability minor",
        )?;

        let mut bus_buf = [0 as c_char; 64];
        // SAFETY: the buffer is valid for the length passed, with one byte held
        // back so it stays NUL-terminated.
        let bus_ok = unsafe { (self.bus)(bus_buf.as_mut_ptr(), bus_buf.len() as c_int - 1, dev) }
            == CUDA_SUCCESS;

        let mut vram_free_bytes = None;
        let mut pcie_gen = None;
        let mut pcie_width = None;
        if let (Some(nvml), true) = (nvml, bus_ok)
            && let Some(h) = nvml.handle(&bus_id(&bus_buf))
        {
            vram_free_bytes = nvml.free_memory(h);
            pcie_gen = nvml.uint_query("nvmlDeviceGetMaxPcieLinkGeneration", h);
            pcie_width = nvml.uint_query("nvmlDeviceGetMaxPcieLinkWidth", h);
            if mem_clock_khz == 0
                && let Some(mhz) = nvml.max_mem_clock_mhz(h)
            {
                mem_clock_khz = mhz.saturating_mul(1000);
            }
        }

        Ok(GpuInfo {
            index: index as u32,
            backend: GpuBackend::Cuda,
            name: buf_to_string(&name_buf),
            compute_capability: (cc_major, cc_minor),
            vram_total_bytes: total as u64,
            vram_free_bytes,
            sm_count,
            mem_bus_width_bits: bus_width,
            mem_clock_khz,
            pcie_gen,
            pcie_width,
            driver_version: driver_version.to_string(),
        })
    }
}

/// The PCI bus id the driver wrote into `buf`, as a C string.
fn bus_id(buf: &[c_char]) -> std::ffi::CString {
    std::ffi::CString::new(buf_to_string(buf)).unwrap_or_default()
}

impl NvidiaApi for DriverNvidia {
    fn devices(&self) -> Result<Vec<Result<GpuInfo, HwError>>, HwError> {
        let lib = load_cuda().ok_or(HwError::DriverNotFound)?;

        let cu_init: Symbol<CuInitFn> = sym(&lib, "cuInit")?;
        let cu_version: Symbol<CuVersionFn> = sym(&lib, "cuDriverGetVersion")?;
        let cu_count: Symbol<CuCountFn> = sym(&lib, "cuDeviceGetCount")?;
        let api = DeviceApi {
            get: sym(&lib, "cuDeviceGet")?,
            name: sym(&lib, "cuDeviceGetName")?,
            mem: sym(&lib, "cuDeviceTotalMem_v2")?,
            attr: sym(&lib, "cuDeviceGetAttribute")?,
            bus: sym(&lib, "cuDeviceGetPCIBusId")?,
        };

        // SAFETY: cuInit takes only a flags argument; 0 is the required value.
        let rc = unsafe { cu_init(0) };
        if rc == CUDA_ERROR_NO_DEVICE {
            return Ok(Vec::new());
        }
        cu_check(rc, "cuInit")?;
        let mut ver: c_int = 0;
        // SAFETY: `ver` is a valid out-pointer.
        cu_check(unsafe { cu_version(&mut ver) }, "cuDriverGetVersion")?;
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid out-pointer.
        let rc = unsafe { cu_count(&mut count) };
        if rc == CUDA_ERROR_NO_DEVICE {
            return Ok(Vec::new());
        }
        cu_check(rc, "cuDeviceGetCount")?;

        let nvml = Nvml::load();
        let driver_version = nvml
            .as_ref()
            .and_then(Nvml::driver_version)
            .unwrap_or_else(|| format!("CUDA driver API {}.{}", ver / 1000, ver % 1000 / 10));

        Ok((0..count.max(0))
            .map(|index| {
                api.describe(index, nvml.as_ref(), &driver_version)
                    .map_err(|e| HwError::Driver(format!("device {index}: {e}")))
            })
            .collect())
    }
}

// ---- copy-bandwidth benchmark (driver API only) ----

type CuCtx = *mut std::ffi::c_void;
type CuDevPtr = u64; // CUdeviceptr (unsigned long long)
type HostPtr = *mut std::ffi::c_void;

struct CtxGuard {
    ctx: CuCtx,
    destroy: unsafe extern "C" fn(CuCtx) -> CuResult,
}

impl CtxGuard {
    /// Destroys the context and reports the result, which `Drop` cannot.
    fn release(self) -> Result<(), HwError> {
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: `ctx` came from a successful cuCtxCreate_v2; `ManuallyDrop`
        // keeps `Drop` from destroying it a second time.
        let code = unsafe { (this.destroy)(this.ctx) };
        cu_check(code, "cuCtxDestroy_v2")
    }
}

impl Drop for CtxGuard {
    /// Error-path cleanup only: a failing `Drop` has nowhere to report the
    /// result, so the success path calls `release` instead.
    fn drop(&mut self) {
        // SAFETY: `ctx` came from a successful cuCtxCreate_v2 and is destroyed once.
        unsafe { (self.destroy)(self.ctx) };
    }
}

struct DeviceBuf {
    ptr: CuDevPtr,
    free: unsafe extern "C" fn(CuDevPtr) -> CuResult,
}

impl DeviceBuf {
    /// Frees the buffer and reports the result, which `Drop` cannot.
    fn release(self) -> Result<(), HwError> {
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: `ptr` came from a successful cuMemAlloc_v2; `ManuallyDrop`
        // keeps `Drop` from freeing it a second time.
        let code = unsafe { (this.free)(this.ptr) };
        cu_check(code, "cuMemFree_v2")
    }
}

impl Drop for DeviceBuf {
    /// Error-path cleanup only; the success path calls `release`.
    fn drop(&mut self) {
        // SAFETY: `ptr` came from a successful cuMemAlloc_v2 and is freed once.
        unsafe { (self.free)(self.ptr) };
    }
}

struct PinnedBuf {
    ptr: HostPtr,
    free: unsafe extern "C" fn(HostPtr) -> CuResult,
}

impl PinnedBuf {
    /// Frees the buffer and reports the result, which `Drop` cannot.
    fn release(self) -> Result<(), HwError> {
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: `ptr` came from a successful cuMemAllocHost_v2; `ManuallyDrop`
        // keeps `Drop` from freeing it a second time.
        let code = unsafe { (this.free)(this.ptr) };
        cu_check(code, "cuMemFreeHost")
    }
}

impl Drop for PinnedBuf {
    /// Error-path cleanup only; the success path calls `release`.
    fn drop(&mut self) {
        // SAFETY: `ptr` came from a successful cuMemAllocHost_v2 and is freed once.
        unsafe { (self.free)(self.ptr) };
    }
}

/// Measures pinned host-to-device and device-to-device bandwidth (bytes/s) on
/// device `index`. The device-to-device figure counts each copied byte twice
/// (one read plus one write).
pub(crate) fn measure_copies(index: u32) -> Result<(f64, f64), HwError> {
    const MIB: usize = 1 << 20;
    const H2D_BYTES: usize = 256 * MIB;
    const H2D_REPS: u32 = 8;
    const D2D_REPS: u32 = 4;

    let lib = load_cuda().ok_or(HwError::DriverNotFound)?;
    type Init = unsafe extern "C" fn(c_uint) -> CuResult;
    type DevGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
    type CtxCreate = unsafe extern "C" fn(*mut CuCtx, c_uint, CuDevice) -> CuResult;
    type CtxDestroy = unsafe extern "C" fn(CuCtx) -> CuResult;
    type MemAlloc = unsafe extern "C" fn(*mut CuDevPtr, usize) -> CuResult;
    type MemFree = unsafe extern "C" fn(CuDevPtr) -> CuResult;
    type HostAlloc = unsafe extern "C" fn(*mut HostPtr, usize) -> CuResult;
    type HostFree = unsafe extern "C" fn(HostPtr) -> CuResult;
    type HtoD = unsafe extern "C" fn(CuDevPtr, *const std::ffi::c_void, usize) -> CuResult;
    type DtoD = unsafe extern "C" fn(CuDevPtr, CuDevPtr, usize) -> CuResult;
    type MemInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult;
    type CtxSync = unsafe extern "C" fn() -> CuResult;

    let cu_init: Init = *sym(&lib, "cuInit")?;
    let cu_dev_get: DevGet = *sym(&lib, "cuDeviceGet")?;
    let cu_ctx_create: CtxCreate = *sym(&lib, "cuCtxCreate_v2")?;
    let cu_ctx_destroy: CtxDestroy = *sym(&lib, "cuCtxDestroy_v2")?;
    let cu_alloc: MemAlloc = *sym(&lib, "cuMemAlloc_v2")?;
    let cu_free: MemFree = *sym(&lib, "cuMemFree_v2")?;
    let cu_host_alloc: HostAlloc = *sym(&lib, "cuMemAllocHost_v2")?;
    let cu_host_free: HostFree = *sym(&lib, "cuMemFreeHost")?;
    let cu_htod: HtoD = *sym(&lib, "cuMemcpyHtoD_v2")?;
    let cu_dtod: DtoD = *sym(&lib, "cuMemcpyDtoD_v2")?;
    let cu_mem_info: MemInfo = *sym(&lib, "cuMemGetInfo_v2")?;
    let cu_sync: CtxSync = *sym(&lib, "cuCtxSynchronize")?;

    // SAFETY: every call below matches the CUDA driver API signature declared
    // above; out-pointers are valid locals, device and host allocations are
    // sized for the copies made on them, and the RAII guards (declared in
    // reverse order of dependence) release everything on every path while
    // `lib` is still loaded.
    unsafe {
        cu_check(cu_init(0), "cuInit")?;
        let mut dev: CuDevice = 0;
        cu_check(cu_dev_get(&mut dev, index as c_int), "cuDeviceGet")?;
        let mut ctx: CuCtx = std::ptr::null_mut();
        cu_check(cu_ctx_create(&mut ctx, 0, dev), "cuCtxCreate_v2")?;
        let ctx_guard = CtxGuard {
            ctx,
            destroy: cu_ctx_destroy,
        };

        let device_alloc = |bytes: usize| -> Result<DeviceBuf, HwError> {
            let mut p: CuDevPtr = 0;
            cu_check(cu_alloc(&mut p, bytes), "cuMemAlloc_v2")?;
            Ok(DeviceBuf {
                ptr: p,
                free: cu_free,
            })
        };

        let mut free_mem = 0usize;
        let mut total_mem = 0usize;
        cu_check(
            cu_mem_info(&mut free_mem, &mut total_mem),
            "cuMemGetInfo_v2",
        )?;

        // Host to device from pinned memory.
        let h2d = {
            let mut hp: HostPtr = std::ptr::null_mut();
            cu_check(cu_host_alloc(&mut hp, H2D_BYTES), "cuMemAllocHost_v2")?;
            let host = PinnedBuf {
                ptr: hp,
                free: cu_host_free,
            };
            let dbuf = device_alloc(H2D_BYTES)?;
            cu_check(cu_htod(dbuf.ptr, host.ptr, H2D_BYTES), "cuMemcpyHtoD_v2")?; // warm-up
            cu_check(cu_sync(), "cuCtxSynchronize")?;
            let t = std::time::Instant::now();
            for _ in 0..H2D_REPS {
                cu_check(cu_htod(dbuf.ptr, host.ptr, H2D_BYTES), "cuMemcpyHtoD_v2")?;
            }
            cu_check(cu_sync(), "cuCtxSynchronize")?;
            let rate = (H2D_BYTES as f64 * H2D_REPS as f64) / t.elapsed().as_secs_f64().max(1e-9);
            dbuf.release()?;
            host.release()?;
            rate
        };

        // Device to device; the copies are asynchronous to the host, hence the syncs.
        let mut free_after = 0usize;
        cu_check(
            cu_mem_info(&mut free_after, &mut total_mem),
            "cuMemGetInfo_v2",
        )?;
        let n = (1usize << 30).min(free_mem.min(free_after) / 4) / MIB * MIB;
        if n == 0 {
            return Err(HwError::Driver(
                "not enough free VRAM for the device copy benchmark".into(),
            ));
        }
        let a = device_alloc(n)?;
        let b = device_alloc(n)?;
        cu_check(cu_dtod(b.ptr, a.ptr, n), "cuMemcpyDtoD_v2")?; // warm-up
        cu_check(cu_sync(), "cuCtxSynchronize")?;
        let t = std::time::Instant::now();
        for _ in 0..D2D_REPS {
            cu_check(cu_dtod(b.ptr, a.ptr, n), "cuMemcpyDtoD_v2")?;
        }
        cu_check(cu_sync(), "cuCtxSynchronize")?;
        let d2d = 2.0 * n as f64 * D2D_REPS as f64 / t.elapsed().as_secs_f64().max(1e-9);

        b.release()?;
        a.release()?;
        ctx_guard.release()?;
        Ok((h2d, d2d))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_device_result_is_named() {
        let err = cu_check(100, "cuInit").unwrap_err().to_string();
        assert!(err.contains("CUDA_ERROR_NO_DEVICE"), "{err}");
        let other = cu_check(5, "cuInit").unwrap_err().to_string();
        assert!(other.contains('5'), "{other}");
    }
}
