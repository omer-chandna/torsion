//! Safe view of the CPU expert kernels' test entry (`native/include/torsion/cpu.h`).

use crate::engine::Status;

unsafe extern "C" {
    fn torsion_cpu_best_isa() -> i32;
    fn torsion_cpu_gemv(
        isa: i32,
        code: i32,
        w: *const u8,
        xq: *const i8,
        xd: *const f32,
        y: *mut f32,
        rows: i32,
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
    let need = format.row_bytes(k).checked_mul(rows);
    assert!(need.is_some_and(|n| w.len() >= n), "w is too short");
    assert!(xq.len() >= k && xd.len() >= k / 32, "xq or xd is too short");
    let (Ok(c_rows), Ok(c_k)) = (i32::try_from(rows), i32::try_from(k)) else {
        return Err(Status::Invalid);
    };
    let mut y = vec![0f32; rows];
    // SAFETY: the native side reads `rows` rows of `k` weights, `k` activations and `k / 32`
    // scales, all checked above, writes `rows` floats, and refuses a `k` it cannot handle.
    let status = unsafe {
        torsion_cpu_gemv(
            isa as i32,
            format as i32,
            w.as_ptr(),
            xq.as_ptr(),
            xd.as_ptr(),
            y.as_mut_ptr(),
            c_rows,
            c_k,
        )
    };
    match status {
        0 => Ok(y),
        raw => Err(Status::from_raw(raw)),
    }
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
    let status = unsafe {
        torsion_cpu_expert_swiglu_quant(
            isa as i32,
            gate.as_ptr(),
            up.as_ptr(),
            q.as_mut_ptr(),
            d.as_mut_ptr(),
            n,
        )
    };
    match status {
        0 => Ok((q, d)),
        raw => Err(Status::from_raw(raw)),
    }
}
