//! Safe view of the test entry of the CPU expert kernels, their thread pool and the stand-in
//! (`native/include/torsion/cpu.h`).

use std::ffi::c_void;
use std::ops::Range;
use std::ptr::{self, NonNull};
use std::time::Duration;

use crate::engine::Status;

/// `torsion_cpu_expert_job`.
#[repr(C)]
struct RawExpertJob {
    w: [*const u8; 3],
    code: [i32; 3],
    xq: *const i8,
    xd: *const f32,
    out: *mut f32,
}

/// `torsion_cpu_pool`.
#[repr(C)]
struct RawPool {
    _opaque: [u8; 0],
}

/// `torsion_cpu_stand_in`.
#[repr(C)]
struct RawStandIn {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn torsion_cpu_best_isa() -> i32;
    fn torsion_cpu_gemv(
        isa: i32,
        code: i32,
        w: *const u8,
        xq: *const i8,
        xd: *const f32,
        y: *mut f32,
        row0: i32,
        row1: i32,
        k: i32,
    ) -> i32;
    fn torsion_cpu_expert_silu(x: f32) -> f32;
    fn torsion_cpu_expert_swiglu_quant(
        isa: i32,
        gate: *const f32,
        up: *const f32,
        q: *mut i8,
        d: *mut f32,
        n: i32,
    ) -> i32;
    fn torsion_cpu_pool_create(threads: i32, out: *mut *mut RawPool) -> i32;
    fn torsion_cpu_pool_destroy(pool: *mut RawPool);
    fn torsion_cpu_pool_threads(pool: *const RawPool) -> i32;
    fn torsion_cpu_pool_begin(pool: *mut RawPool) -> i32;
    fn torsion_cpu_pool_end(pool: *mut RawPool) -> i32;
    fn torsion_cpu_pool_run(pool: *mut RawPool, jobs: *const RawExpertJob, n: i32) -> i32;
    fn torsion_cpu_stand_in_create(
        patience_ms: i32,
        work: unsafe extern "C" fn(*mut c_void, *const RawStandIn),
        ctx: *mut c_void,
        out: *mut *mut RawStandIn,
    ) -> i32;
    fn torsion_cpu_stand_in_destroy(s: *mut RawStandIn);
    fn torsion_cpu_stand_in_begin(s: *mut RawStandIn);
    fn torsion_cpu_stand_in_end(s: *mut RawStandIn);
    fn torsion_cpu_stand_in_leave(s: *mut RawStandIn);
    fn torsion_cpu_stand_in_come_back(s: *mut RawStandIn);
    fn torsion_cpu_stand_in_wanted(s: *const RawStandIn) -> i32;
}

fn check(status: i32) -> Result<(), Status> {
    match status {
        0 => Ok(()),
        raw => Err(Status::from_raw(raw)),
    }
}

/// Version of the kernels, slowest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Isa {
    /// The scalar reference the GPU kernels are checked against, not a version engines run.
    Reference = -1,
    Scalar = 0,
    Avx2 = 1,
    Avx512 = 2,
}

/// Weight formats of the kernels (the `kQt*` codes of `native/cuda/qtypes.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Q8_0 = 0,
    Q4K = 1,
    Q6K = 2,
    Q5K = 3,
    Iq4Xs = 4,
}

impl Format {
    /// Bytes of a row of `k` weights, `k` a multiple of 256.
    pub fn row_bytes(self, k: usize) -> usize {
        k / 256
            * match self {
                Self::Q8_0 => 8 * 34,
                Self::Q4K => 144,
                Self::Q5K => 176,
                Self::Q6K => 210,
                Self::Iq4Xs => 136,
            }
    }
}

/// The fastest version this CPU and OS can run.
pub fn best_isa() -> Isa {
    // SAFETY: no arguments; thread-safe.
    match unsafe { torsion_cpu_best_isa() } {
        2 => Isa::Avx512,
        1 => Isa::Avx2,
        _ => Isa::Scalar,
    }
}

/// `rows` rows of `k` weights times the activations `xq` (in `[-127, 127]`, one scale in `xd` per
/// 32). `k` must be a positive multiple of 256 (else [`Status::Invalid`]); a version this CPU lacks
/// gives [`Status::Unsupported`].
///
/// # Panics
/// If a slice is shorter than `rows` and `k` ask for.
pub fn gemv(
    isa: Isa,
    format: Format,
    w: &[u8],
    xq: &[i8],
    xd: &[f32],
    rows: usize,
    k: usize,
) -> Result<Vec<f32>, Status> {
    let mut y = vec![0f32; rows];
    gemv_rows(isa, format, w, xq, xd, &mut y, 0..rows, k)?;
    Ok(y)
}

/// [`gemv`] for some rows of the matrix `w`: row `r` goes to `y[r]`, and the rest of `y` is left
/// alone.
///
/// # Panics
/// If a slice is shorter than `rows.end` and `k` ask for.
#[allow(clippy::too_many_arguments)] // As the native function.
pub fn gemv_rows(
    isa: Isa,
    format: Format,
    w: &[u8],
    xq: &[i8],
    xd: &[f32],
    y: &mut [f32],
    rows: Range<usize>,
    k: usize,
) -> Result<(), Status> {
    let need = format.row_bytes(k).checked_mul(rows.end);
    assert!(need.is_some_and(|n| w.len() >= n), "w is too short");
    assert!(xq.len() >= k && xd.len() >= k / 32, "xq or xd is too short");
    assert!(y.len() >= rows.end, "y is too short");
    let (Ok(row0), Ok(row1), Ok(c_k)) = (
        i32::try_from(rows.start),
        i32::try_from(rows.end),
        i32::try_from(k),
    ) else {
        return Err(Status::Invalid);
    };
    // SAFETY: the native side reads rows below `rows.end` of `k` weights, `k` activations and
    // `k / 32` scales and writes `y` below `rows.end`, all checked above. It refuses a `k` it cannot
    // handle and a range that ends before it starts.
    check(unsafe {
        torsion_cpu_gemv(
            isa as i32,
            format as i32,
            w.as_ptr(),
            xq.as_ptr(),
            xd.as_ptr(),
            y.as_mut_ptr(),
            row0,
            row1,
            c_k,
        )
    })
}

/// The routed experts' SiLU (`native/core/expert_act.h`), the same bits as on the GPU.
pub fn expert_silu(x: f32) -> f32 {
    // SAFETY: a pure function of its argument.
    unsafe { torsion_cpu_expert_silu(x) }
}

/// `up * expert_silu(gate)` quantized to q8_1: one value per input and one scale per 32. The length
/// must be a multiple of 32 (else [`Status::Invalid`], as for [`Isa::Reference`]); a version this
/// CPU lacks gives [`Status::Unsupported`].
///
/// # Panics
/// If `gate` and `up` differ in length.
pub fn expert_swiglu_quant(
    isa: Isa,
    gate: &[f32],
    up: &[f32],
) -> Result<(Vec<i8>, Vec<f32>), Status> {
    assert_eq!(gate.len(), up.len(), "gate and up differ in length");
    let n = i32::try_from(gate.len()).map_err(|_| Status::Invalid)?;
    let (mut q, mut d) = (vec![0i8; gate.len()], vec![0f32; gate.len() / 32]);
    // SAFETY: the native side reads `n` floats from each input, writes `n` values and `n / 32`
    // scales, and refuses an `n` that is not a multiple of 32.
    check(unsafe {
        torsion_cpu_expert_swiglu_quant(
            isa as i32,
            gate.as_ptr(),
            up.as_ptr(),
            q.as_mut_ptr(),
            d.as_mut_ptr(),
            n,
        )
    })?;
    Ok((q, d))
}

/// Values of a column that goes through the experts.
pub const EXPERT_DIM: usize = 2048;
/// Rows of an expert's gate and up matrices.
pub const EXPERT_FFN: usize = 512;

/// One expert applied to one column.
#[derive(Debug, Clone, Copy)]
pub struct ExpertJob<'a> {
    /// Gate and up, [`EXPERT_FFN`] rows of [`EXPERT_DIM`] weights each, and down, the transposed
    /// shape.
    pub w: [&'a [u8]; 3],
    pub formats: [Format; 3],
    /// [`EXPERT_DIM`] activations in `[-127, 127]`, and one scale per 32.
    pub xq: &'a [i8],
    pub xd: &'a [f32],
}

/// The worker pool that computes batches of experts (`native/cpu/expert_pool.h`).
#[derive(Debug)]
pub struct ExpertPool(NonNull<RawPool>);

impl ExpertPool {
    /// A pool of `threads` threads, the calling one included: 1 to 1024 (else [`Status::Invalid`]).
    pub fn new(threads: usize) -> Result<Self, Status> {
        let threads = i32::try_from(threads).map_err(|_| Status::Invalid)?;
        let mut pool = ptr::null_mut();
        // SAFETY: `pool` is a valid place for the handle.
        check(unsafe { torsion_cpu_pool_create(threads, &mut pool) })?;
        Ok(Self(NonNull::new(pool).expect("a created pool")))
    }

    /// Threads that take part: fewer than asked for if the OS refused to start some.
    pub fn threads(&self) -> usize {
        // SAFETY: the handle is live until drop.
        unsafe { torsion_cpu_pool_threads(self.0.as_ptr()) as usize }
    }

    /// Wakes the workers; they spin until [`Self::end`].
    pub fn begin(&mut self) -> Result<(), Status> {
        // SAFETY: the handle is live, and `&mut` keeps other calls away.
        check(unsafe { torsion_cpu_pool_begin(self.0.as_ptr()) })
    }

    /// Sends the workers to sleep.
    pub fn end(&mut self) -> Result<(), Status> {
        // SAFETY: as in `begin`.
        check(unsafe { torsion_cpu_pool_end(self.0.as_ptr()) })
    }

    /// Computes all jobs; job `i` writes the `i`-th [`EXPERT_DIM`] values of `out`.
    ///
    /// # Panics
    /// If a slice of a job is too short, or `out` has not [`EXPERT_DIM`] values per job.
    pub fn run(&mut self, jobs: &[ExpertJob<'_>], out: &mut [f32]) -> Result<(), Status> {
        assert_eq!(out.len(), jobs.len() * EXPERT_DIM, "length of out");
        let shapes = [
            (EXPERT_FFN, EXPERT_DIM),
            (EXPERT_FFN, EXPERT_DIM),
            (EXPERT_DIM, EXPERT_FFN),
        ];
        let raw: Vec<RawExpertJob> = jobs
            .iter()
            .zip(out.as_chunks_mut::<EXPERT_DIM>().0)
            .map(|(job, out)| {
                for ((w, format), (rows, k)) in job.w.iter().zip(job.formats).zip(shapes) {
                    assert!(w.len() >= rows * format.row_bytes(k), "w is too short");
                }
                assert!(
                    job.xq.len() >= EXPERT_DIM && job.xd.len() >= EXPERT_DIM / 32,
                    "xq or xd is too short"
                );
                RawExpertJob {
                    w: job.w.map(<[u8]>::as_ptr),
                    code: job.formats.map(|f| f as i32),
                    xq: job.xq.as_ptr(),
                    xd: job.xd.as_ptr(),
                    out: out.as_mut_ptr(),
                }
            })
            .collect();
        let n = i32::try_from(raw.len()).map_err(|_| Status::Invalid)?;
        // SAFETY: every matrix, column and output has the size the native side uses, checked above;
        // they are borrowed until the call returns, which is after the workers' last access.
        check(unsafe { torsion_cpu_pool_run(self.0.as_ptr(), raw.as_ptr(), n) })
    }
}

impl Drop for ExpertPool {
    fn drop(&mut self) {
        // SAFETY: the handle came from `torsion_cpu_pool_create` and is not used again.
        unsafe { torsion_cpu_pool_destroy(self.0.as_ptr()) }
    }
}

/// Whether the owner of the work has come back, for the work itself.
pub struct Wanted(*const RawStandIn);

impl Wanted {
    pub fn get(&self) -> bool {
        // SAFETY: made for the time of a call from the live stand-in.
        unsafe { torsion_cpu_stand_in_wanted(self.0) != 0 }
    }
}

type Work = Box<dyn Fn(&Wanted) + Send + Sync>;

/// The thread that goes on with the owner's work while that one is stuck (`native/cpu/stand_in.h`).
/// The owner is whoever has this value; it cannot be sent to another thread.
pub struct StandIn {
    raw: NonNull<RawStandIn>,
    /// What `raw` calls, as a thin pointer.
    work: *mut Work,
}

impl StandIn {
    pub fn new(
        patience: Duration,
        work: impl Fn(&Wanted) + Send + Sync + 'static,
    ) -> Result<Self, Status> {
        unsafe extern "C" fn call(ctx: *mut c_void, s: *const RawStandIn) {
            // SAFETY: `ctx` is the `Work` below, freed only after the stand-in is destroyed. A panic
            // cannot leave an `extern "C"` function: it aborts the process.
            unsafe { (*ctx.cast::<Work>())(&Wanted(s)) }
        }
        let patience = i32::try_from(patience.as_millis()).map_err(|_| Status::Invalid)?;
        let work: *mut Work = Box::into_raw(Box::new(Box::new(work)));
        let mut raw = ptr::null_mut();
        // SAFETY: `call` fits `work`, which outlives the stand-in.
        let made =
            check(unsafe { torsion_cpu_stand_in_create(patience, call, work.cast(), &mut raw) });
        if let Err(e) = made {
            // SAFETY: from `into_raw`, and nothing was created that could use it.
            drop(unsafe { Box::from_raw(work) });
            return Err(e);
        }
        Ok(Self {
            raw: NonNull::new(raw).expect("a created stand-in"),
            work,
        })
    }

    /// Runs `f` as the owner, who has the turn except inside [`Turn::away`].
    pub fn owned<R>(&mut self, f: impl FnOnce(&mut Turn<'_>) -> R) -> R {
        struct End<'a>(&'a mut StandIn);
        impl Drop for End<'_> {
            fn drop(&mut self) {
                // SAFETY: live, and begun below on this thread.
                unsafe { torsion_cpu_stand_in_end(self.0.raw.as_ptr()) }
            }
        }
        // SAFETY: live; `&mut` keeps a second begin away.
        unsafe { torsion_cpu_stand_in_begin(self.raw.as_ptr()) }
        let end = End(self);
        f(&mut Turn(&mut *end.0))
    }
}

/// The owner's turn.
pub struct Turn<'a>(&'a mut StandIn);

impl Turn<'_> {
    /// Lets go of the turn while `f` runs.
    pub fn away<R>(&mut self, f: impl FnOnce() -> R) -> R {
        struct Back(*mut RawStandIn);
        impl Drop for Back {
            fn drop(&mut self) {
                // SAFETY: as below, and after `leave`.
                unsafe { torsion_cpu_stand_in_come_back(self.0) }
            }
        }
        let raw = self.0.raw.as_ptr();
        // SAFETY: live, between begin and end, on the owner's thread.
        unsafe { torsion_cpu_stand_in_leave(raw) }
        let _back = Back(raw);
        f()
    }
}

impl Drop for StandIn {
    fn drop(&mut self) {
        // SAFETY: from create, with the turn given back, and not used again. Its thread has ended when
        // destroy returns, so nothing uses `work` any more, which came from `into_raw`.
        unsafe {
            torsion_cpu_stand_in_destroy(self.raw.as_ptr());
            drop(Box::from_raw(self.work));
        }
    }
}
