//! The CPU expert kernels (`native/cpu/`) against the scalar reference
//! `native/core/ref/quant_ref.cpp`, which the GPU kernels equal bit for bit, and the routed experts'
//! activation (`native/core/expert_act.h`) against its definition, and the worker pool
//! (`native/cpu/expert_pool.h`) against the scalar kernels. Every instruction set this CPU
//! has is checked; no GPU needed.

use std::io::Write as _;
use std::sync::{Once, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use torsion_sys::cpu::{
    EXPERT_DIM, EXPERT_FFN, ExpertJob, ExpertPool, Format, Isa, best_isa, expert_silu,
    expert_swiglu_quant, gemv, gemv_rows,
};
use torsion_sys::engine::Status;

const FORMATS: [Format; 5] = [
    Format::Q8_0,
    Format::Q4K,
    Format::Q5K,
    Format::Q6K,
    Format::Iq4Xs,
];
const ISAS: [Isa; 3] = [Isa::Scalar, Isa::Avx2, Isa::Avx512];
/// Row lengths: 2, 8, 1 and 3 super-blocks.
const KS: [usize; 4] = [512, 2048, 256, 768];
const ROWS: usize = 64;

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// How the fp16 scales of a block are drawn.
#[derive(Debug, Clone, Copy)]
enum Scales {
    /// 2^-11 to 2^-10, as in real models: every call of a row matters, so a wrong order or a
    /// missing FMA shows.
    Close,
    /// Any finite fp16: both signs, zeros, subnormals and the largest values.
    AnyFinite,
    Zero,
}

fn fp16(rng: &mut Rng, scales: Scales) -> u16 {
    match scales {
        Scales::Close => 0x1000 + rng.below(0x400) as u16,
        Scales::AnyFinite => {
            let h = rng.next() as u16;
            if h & 0x7C00 == 0x7C00 { h & !0x4000 } else { h }
        }
        Scales::Zero => 0,
    }
}

/// `ROWS * k` weights: random bytes, with the blocks' fp16 fields drawn from `scales`.
fn weights(rng: &mut Rng, format: Format, k: usize, scales: Scales) -> Vec<u8> {
    matrix(rng, format, ROWS, k, scales)
}

fn matrix(rng: &mut Rng, format: Format, rows: usize, k: usize, scales: Scales) -> Vec<u8> {
    let mut w: Vec<u8> = (0..rows * format.row_bytes(k))
        .map(|_| rng.next() as u8)
        .collect();
    let (block, fields): (usize, &[usize]) = match format {
        Format::Q8_0 => (34, &[0]),
        Format::Q4K => (144, &[0, 2]),
        Format::Q5K => (176, &[0, 2]),
        Format::Q6K => (210, &[208]),
        Format::Iq4Xs => (136, &[0]),
    };
    for blk in w.chunks_exact_mut(block) {
        for &at in fields {
            blk[at..at + 2].copy_from_slice(&fp16(rng, scales).to_le_bytes());
        }
    }
    w
}

fn random_xq(rng: &mut Rng, k: usize) -> Vec<i8> {
    (0..k)
        .map(|_| (rng.below(255) as i32 - 127) as i8)
        .collect()
}

/// Activation scales as the q8_1 quantizer leaves them: non-negative values an fp16 holds exactly.
fn random_xd(rng: &mut Rng, k: usize) -> Vec<f32> {
    (0..k / 32)
        .map(|_| (1024 + rng.below(1024)) as f32 / (1u32 << (12 + rng.below(4))) as f32)
        .collect()
}

/// The instruction sets to test: those this CPU has. Their names are printed past the test harness's
/// capture, so that a green run says what it covered.
fn isas() -> impl Iterator<Item = Isa> {
    static PRINT: Once = Once::new();
    PRINT.call_once(|| {
        let (tested, missing): (Vec<Isa>, Vec<Isa>) =
            ISAS.into_iter().partition(|&i| i <= best_isa());
        let line = format!("cpu_kernels: tested {tested:?}, this CPU lacks {missing:?}\n");
        // A closed stderr is no reason to fail.
        let _ = std::io::stderr().write_all(line.as_bytes());
    });
    ISAS.into_iter().filter(|&i| i <= best_isa())
}

/// Every instruction set of this CPU gives the reference's bits on every row.
fn check(what: &str, format: Format, k: usize, w: &[u8], xq: &[i8], xd: &[f32]) {
    let run = |isa| gemv(isa, format, w, xq, xd, ROWS, k);
    let want = run(Isa::Reference).expect("the reference runs everywhere");
    assert!(
        want.iter().all(|v| v.is_finite()),
        "{what}: bad test data, the reference is not finite"
    );
    for isa in isas() {
        let got = run(isa).expect("a supported instruction set runs");
        let bad: Vec<usize> = (0..ROWS)
            .filter(|&r| got[r].to_bits() != want[r].to_bits())
            .collect();
        assert!(
            bad.is_empty(),
            "{what}, {format:?}, K = {k}, {isa:?}: {} of {ROWS} rows differ; row {}: got {:e}, want {:e}",
            bad.len(),
            bad[0],
            got[bad[0]],
            want[bad[0]],
        );
    }
}

#[test]
fn random_blocks_equal_the_reference() {
    let mut rng = Rng(1);
    for format in FORMATS {
        for k in KS {
            for scales in [Scales::Close, Scales::AnyFinite] {
                let w = weights(&mut rng, format, k, scales);
                let (xq, xd) = (random_xq(&mut rng, k), random_xd(&mut rng, k));
                check(&format!("{scales:?} scales"), format, k, &w, &xq, &xd);
            }
        }
    }
}

/// The largest dot products the formats allow, where a 16-bit intermediate would saturate.
#[test]
fn extreme_activations_equal_the_reference() {
    let mut rng = Rng(2);
    for format in FORMATS {
        for k in KS {
            let xd = random_xd(&mut rng, k);
            let mut w = weights(&mut rng, format, k, Scales::Close);
            for x in [-127i8, 127] {
                check("random weights", format, k, &w, &vec![x; k], &xd);
            }
            // Every weight byte 0x00, 0x80 (Q8_0's -128) and 0xFF (the largest K-quant values),
            // fp16 scales kept.
            let scaled = w.clone();
            for byte in [0x00u8, 0x80, 0xFF] {
                w.fill(byte);
                copy_scales(format, &scaled, &mut w);
                for x in [-127i8, 127] {
                    check(
                        &format!("weights {byte:#04x}"),
                        format,
                        k,
                        &w,
                        &vec![x; k],
                        &xd,
                    );
                }
            }
        }
    }
}

fn copy_scales(format: Format, from: &[u8], to: &mut [u8]) {
    let (block, fields) = match format {
        Format::Q8_0 => (34, 0..2),
        Format::Q4K => (144, 0..4),
        Format::Q5K => (176, 0..4),
        Format::Q6K => (210, 208..210),
        Format::Iq4Xs => (136, 0..2),
    };
    for (f, t) in from.chunks_exact(block).zip(to.chunks_exact_mut(block)) {
        t[fields.clone()].copy_from_slice(&f[fields.clone()]);
    }
}

#[test]
fn zero_scales_equal_the_reference() {
    let mut rng = Rng(3);
    for format in FORMATS {
        for k in KS {
            let xq = random_xq(&mut rng, k);
            let xd = random_xd(&mut rng, k);
            let zero = weights(&mut rng, format, k, Scales::Zero);
            check("zero weight scales", format, k, &zero, &xq, &xd);
            let w = weights(&mut rng, format, k, Scales::Close);
            check(
                "zero activation scales",
                format,
                k,
                &w,
                &xq,
                &vec![0.0; k / 32],
            );
            check("zero activations", format, k, &w, &vec![0; k], &xd);
        }
    }
}

/// The pool gives each thread some rows of a matrix: a range computes its own rows, with the bits of
/// the whole, and writes nothing else.
#[test]
fn a_range_of_rows_equals_those_rows_of_the_whole() {
    const ENDS: [usize; 7] = [0, 1, 8, 8, 31, 57, ROWS];
    let untouched = f32::from_bits(0x7FC0_1234);
    let mut rng = Rng(4);
    for format in FORMATS {
        for k in KS {
            let w = weights(&mut rng, format, k, Scales::Close);
            let (xq, xd) = (random_xq(&mut rng, k), random_xd(&mut rng, k));
            let want = gemv(Isa::Reference, format, &w, &xq, &xd, ROWS, k).expect("reference");
            for isa in isas().chain([Isa::Reference]) {
                for ends in ENDS.windows(2) {
                    let rows = ends[0]..ends[1];
                    let mut y = [untouched; ROWS];
                    gemv_rows(isa, format, &w, &xq, &xd, &mut y, rows.clone(), k)
                        .expect("a supported instruction set runs");
                    for (r, got) in y.iter().enumerate() {
                        let want = if rows.contains(&r) {
                            want[r]
                        } else {
                            untouched
                        };
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "{format:?}, K = {k}, {isa:?}, rows {rows:?}: row {r}"
                        );
                    }
                }
            }
        }
    }
}

/// `best_isa` agrees with the standard library, which also checks that the OS saves the registers.
#[test]
fn best_isa_matches_the_cpu() {
    #[cfg(target_arch = "x86_64")]
    let want = {
        let avx2 = is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c");
        let avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni");
        match (avx2, avx512) {
            (true, true) => Isa::Avx512,
            (true, false) => Isa::Avx2,
            _ => Isa::Scalar,
        }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let want = Isa::Scalar;
    assert_eq!(best_isa(), want);
}

#[test]
fn an_instruction_set_the_cpu_lacks_is_refused() {
    let (w, xq, xd) = (vec![0u8; 144], vec![0i8; 256], vec![0f32; 8]);
    for isa in ISAS.into_iter().filter(|&i| i > best_isa()) {
        assert_eq!(
            gemv(isa, Format::Q4K, &w, &xq, &xd, 1, 256),
            Err(Status::Unsupported)
        );
    }
}

#[test]
fn a_row_length_that_is_not_whole_super_blocks_is_refused() {
    let (w, xq, xd) = (vec![0u8; 34 * 4], vec![0i8; 128], vec![0f32; 4]);
    assert_eq!(
        gemv(Isa::Scalar, Format::Q8_0, &w, &xq, &xd, 1, 128),
        Err(Status::Invalid)
    );
}

// ---- The routed experts' activation: q8_1 of up * silu(gate).

/// Inputs where a step of the activation changes behaviour.
const SPECIALS: [f32; 34] = [
    0.0,
    -0.0,
    87.0,
    -87.0,
    88.5,
    -88.5,
    1e30,
    -1e30,
    f32::MIN_POSITIVE,
    -f32::MIN_POSITIVE,
    1.175_494_2e-38, // the largest subnormal
    -1.175_494_2e-38,
    2.350_988_6e-38, // half of it rounds up to the smallest normal
    -2.350_988_6e-38,
    2.350_988_7e-38,
    1e-45, // the smallest subnormal
    -1e-45,
    1e-40,
    -1e-40,
    1.0,
    -1.0,
    0.346_573_6, // ln2 / 2, where the range reduction changes n
    -0.346_573_6,
    1e-20,
    -1e-20,
    5.96e-8, // about 2^-24, the smallest fp16
    6.1e-5,  // about 2^-14, the smallest normal fp16
    127.0,
    16_376.0,
    -30.0,
    200.0,
    3e38,
    f32::MAX,
    f32::MIN,
];

fn flush(x: f32) -> f32 {
    if x.abs() <= f32::MIN_POSITIVE { 0.0 } else { x }
}

/// The nearest fp16 (ties to even) of a non-negative number: infinity from 65,520 up.
fn nearest_fp16(x: f32) -> f32 {
    if x >= 65_520.0 {
        return f32::INFINITY;
    }
    let x = f64::from(x);
    let unit = if x < 2f64.powi(-14) {
        2f64.powi(-24)
    } else {
        2f64.powi(x.log2().floor() as i32 - 10)
    };
    ((x / unit).round_ties_even() * unit) as f32
}

/// The activation of one block, as `expert_act.h` defines it on top of [`expert_silu`].
fn swiglu_quant_block(gate: &[f32], up: &[f32]) -> (Vec<i8>, f32) {
    let v: Vec<f32> = gate
        .iter()
        .zip(up)
        .map(|(&g, &u)| flush(flush(u) * expert_silu(g)))
        .collect();
    let d = flush(v.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0);
    if d == 0.0 || d == f32::INFINITY {
        return (vec![0; v.len()], d);
    }
    // f32::round rounds halves away from zero, as the GPU's roundf.
    let q = v.iter().map(|x| (x / d).round() as i8).collect();
    (q, nearest_fp16(d))
}

/// The scalar version follows the definition, and every other instruction set the scalar version.
fn check_swiglu(what: &str, gate: &[f32], up: &[f32]) {
    let (q, d) = expert_swiglu_quant(Isa::Scalar, gate, up).expect("scalar runs everywhere");
    for (b, (g, u)) in gate.chunks(32).zip(up.chunks(32)).enumerate() {
        let (want_q, want_d) = swiglu_quant_block(g, u);
        assert_eq!(d[b].to_bits(), want_d.to_bits(), "{what}: scale {b}");
        assert_eq!(
            q[32 * b..32 * b + 32],
            want_q,
            "{what}: values of block {b}"
        );
    }
    for isa in isas() {
        let (got_q, got_d) = expert_swiglu_quant(isa, gate, up).expect("a supported ISA runs");
        for b in 0..d.len() {
            let at = 32 * b..32 * b + 32;
            assert_eq!(
                (&got_q[at.clone()], got_d[b].to_bits()),
                (&q[at.clone()], d[b].to_bits()),
                "{what}, {isa:?}: block {b}, gate {:?}, up {:?}",
                &gate[at.clone()],
                &up[at],
            );
        }
    }
}

/// Uniform in `[-scale, scale)`.
fn uniform(rng: &mut Rng, scale: f32) -> f32 {
    ((rng.next() >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * scale
}

#[test]
fn expert_silu_is_within_4_ulp() {
    let ulp = |x: f64| {
        let next = f32::from_bits((x.abs() as f32).to_bits() + 1);
        f64::from(next) - f64::from(x.abs() as f32)
    };
    let mut worst = (0f64, 0f32);
    let mut check = |x: f32| {
        let want = f64::from(x) / (1.0 + (-f64::from(x)).exp());
        let err = (f64::from(expert_silu(x)) - want).abs() / ulp(want);
        if err > worst.0 {
            worst = (err, x);
        }
    };
    for i in -(1 << 19)..=(1 << 19) {
        check(80.0 * i as f32 / (1 << 19) as f32);
    }
    // Every magnitude down to the smallest whose half is still a normal number.
    let mut rng = Rng(10);
    for bits in (f32::to_bits(2.4e-38)..f32::to_bits(80.0)).step_by(4099) {
        let x = f32::from_bits(bits + rng.below(4096) as u32);
        check(x.min(80.0));
        check(-x.min(80.0));
    }
    assert!(worst.0 <= 4.0, "{} ulp at {:e}", worst.0, worst.1);
}

#[test]
fn expert_silu_of_special_values() {
    let bits = |x: f32| expert_silu(x).to_bits();
    assert_eq!(bits(0.0), 0f32.to_bits());
    assert_eq!(bits(-0.0), (-0f32).to_bits());
    for x in [1e-45f32, 1e-40, f32::MIN_POSITIVE, 2.350_988_6e-38] {
        assert_eq!(bits(x), 0f32.to_bits(), "{x:e}");
        assert_eq!(bits(-x), (-0f32).to_bits(), "-{x:e}");
    }
    assert_eq!(expert_silu(2.4e-38), 1.2e-38);
    for x in [87.0f32, 88.5, 200.0, 1e30, f32::MAX] {
        assert_eq!(expert_silu(x), x);
    }
    // Below -87 the value stays that of -87.
    for x in [-87.0f32, -88.5, -200.0, -1e30, f32::MIN] {
        assert_eq!(bits(x), bits(-87.0), "{x:e}");
    }
    assert!((-1.5e-36..-1.4e-36).contains(&expert_silu(-87.0)));
}

#[test]
fn expert_activation_of_random_values_is_the_same_on_every_isa() {
    const N: usize = 1 << 20;
    let mut rng = Rng(11);
    // As in the model; then blocks of every magnitude, where scales leave the fp16 range below and
    // products and quotients the normal floats; then any finite bits.
    let mut draw = |f: &mut dyn FnMut(&mut Rng, usize) -> f32| -> Vec<f32> {
        (0..N).map(|i| f(&mut rng, i)).collect()
    };
    let gate = draw(&mut |r, _| uniform(r, 12.0));
    let up = draw(&mut |r, _| uniform(r, 6.0));
    check_swiglu("model-like values", &gate, &up);

    let scale = |i: usize| 2f32.powi(-((i / 32 % 150) as i32));
    let small = draw(&mut |r, i| uniform(r, 1.0) * scale(i));
    check_swiglu("small up", &gate, &small);
    check_swiglu("small gate", &small, &up);

    let any = |r: &mut Rng, _: usize| f32::from_bits(r.next() as u32 & 0xBFFF_FFFF);
    let (gate, up) = (draw(&mut { any }), draw(&mut { any }));
    check_swiglu("any magnitude below 2", &gate, &up);

    // All finite numbers with an even exponent: many scales are beyond fp16, many products overflow.
    let any = |r: &mut Rng, _: usize| f32::from_bits(r.next() as u32 & 0xFF7F_FFFF);
    let (gate, up) = (draw(&mut { any }), draw(&mut { any }));
    check_swiglu("any magnitude", &gate, &up);
    let scale = |i: usize| 2f32.powi((i / 32 % 128) as i32);
    let large = draw(&mut |r, i| uniform(r, 1.0) * scale(i));
    let gate = draw(&mut |r, _| uniform(r, 12.0));
    check_swiglu("large up", &gate, &large);
}

/// Every pair of special inputs, in blocks whose other values are zero, small or ordinary.
#[test]
fn expert_activation_of_special_values_is_the_same_on_every_isa() {
    let (mut gate, mut up) = (Vec::new(), Vec::new());
    let mut rng = Rng(12);
    for g in SPECIALS {
        for u in SPECIALS {
            for filler in [0.0, 1e-37, 1e-5, 1.0] {
                let at = gate.len() + rng.below(32) as usize;
                gate.extend((0..32).map(|_| uniform(&mut rng, 4.0)));
                up.extend((0..32).map(|_| uniform(&mut rng, filler)));
                (gate[at], up[at]) = (g, u);
            }
        }
    }
    check_swiglu("special values", &gate, &up);
}

/// Quotients of exactly k + 1/2, which round away from zero, and their neighbours.
#[test]
fn expert_quantization_rounds_halves_away_from_zero() {
    // silu(x) = x from 87 up, so up * silu(gate) is up * 128 exactly. The largest value is 127 * 128:
    // d = 128 and a quotient is its up.
    for sign in [1.0f32, -1.0] {
        let mut up = vec![0f32; 32 * 128];
        let mut want = vec![0i8; up.len()];
        for k in 0..127usize {
            let half = k as f32 + 0.5;
            up[32 * k] = 127.0;
            want[32 * k] = 127;
            for (i, x, q) in [
                (1, half, k + 1),
                (2, f32::from_bits(half.to_bits() - 1), k),
                (3, f32::from_bits(half.to_bits() + 1), k + 1),
                (4, k as f32, k),
            ] {
                up[32 * k + i] = sign * x;
                want[32 * k + i] = (sign * q as f32) as i8;
            }
        }
        let gate = vec![128f32; up.len()];
        for isa in isas() {
            let (q, d) = expert_swiglu_quant(isa, &gate, &up).expect("a supported ISA runs");
            assert!(q == want, "{isa:?}, sign {sign}");
            assert!(d[..127].iter().all(|&d| d == 128.0), "{isa:?}");
        }
        check_swiglu("halves", &gate, &up);
    }
}

/// From 65,520 up the stored scale is infinite. The values still come from the f32 scale, until a
/// product overflows and that scale is infinite too: then they are all 0.
#[test]
fn a_scale_beyond_fp16_is_infinite_and_an_overflow_gives_zeros() {
    let first: f32 = 65_520.0 * 127.0 / 128.0; // silu(128) = 128, so d = up * 128 / 127
    for (gate, up, want_d, want_q) in [
        (128.0f32, first.next_down(), 65_504.0, 127i8),
        (128.0, first, f32::INFINITY, 127),
        (128.0, -first, f32::INFINITY, -127),
        (1.0, f32::MAX, f32::INFINITY, 127),
        (1e30, 1e30, f32::INFINITY, 0),
        (1e30, -1e30, f32::INFINITY, 0),
        (200.0, 3e38, f32::INFINITY, 0),
    ] {
        for at in 0..32 {
            let (mut g, mut u) = ([1f32; 32], [1f32; 32]);
            (g[at], u[at]) = (gate, up);
            let mut want = [0i8; 32];
            want[at] = want_q;
            for isa in isas() {
                let (q, d) = expert_swiglu_quant(isa, &g, &u).expect("a supported ISA runs");
                assert_eq!(
                    (&q[..], d[0]),
                    (&want[..], want_d),
                    "{isa:?}: gate {gate:e}, up {up:e} at {at}"
                );
            }
        }
    }
}

/// Gates where fusing the smallest step of the range reduction, `n * kLn2Lo`, or not changes the
/// last bit of silu. Only 38 floats have this property, so random ones do not find it.
const FUSED_STEP_GATES: [u32; 12] = [
    0xC0C7_994E, // -6.24
    0xC147_987D,
    0xC147_9AE4,
    0xC1C7_9985,
    0xC1C7_9BEB,
    0xC247_9868,
    0xC247_A800,
    0xC266_1811,
    0xC266_2708,
    0xC279_86EB,
    0xC280_ECED,
    0xC292_F22C, // -73.47
];

/// Quantizing hides most last-bit differences in silu(gate). Here each product is the first one at or
/// the last one below a threshold between two integers, so that a silu one ulp off shows.
#[test]
fn every_isa_computes_silu_to_the_last_bit() {
    const BLOCKS: usize = 1 << 14;
    let mut rng = Rng(13);
    let (mut gate, mut up) = (vec![0f32; 32 * BLOCKS], vec![0f32; 32 * BLOCKS]);
    for b in 0..BLOCKS {
        (gate[32 * b], up[32 * b]) = (128.0, 127.0); // the largest value: the block's scale is 128
        for i in (2..32).step_by(2) {
            let g = match FUSED_STEP_GATES.get(b) {
                Some(&bits) => f32::from_bits(bits),
                None => uniform(&mut rng, if b % 2 == 0 { 80.0 } else { 4.0 }),
            };
            let s = expert_silu(g).abs();
            let threshold = 128.0 * (rng.below(126) as f32 + 0.5);
            let mut u = threshold / s;
            while u * s >= threshold {
                u = u.next_down();
            }
            while u * s < threshold {
                u = u.next_up();
            }
            let at = 32 * b + i;
            (gate[at], up[at]) = (g, u);
            (gate[at + 1], up[at + 1]) = (g, u.next_down());
        }
    }
    check_swiglu("thresholds", &gate, &up);
}

/// Infinite and NaN inputs need no agreed result, but must not crash or give -128, which the matrix
/// kernels do not take.
#[test]
fn expert_activation_survives_non_finite_values() {
    for x in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let (mut gate, mut up) = (vec![1f32; 64], vec![1f32; 64]);
        gate[3] = x;
        up[40] = x;
        for isa in isas() {
            let (q, _) = expert_swiglu_quant(isa, &gate, &up).expect("a supported ISA runs");
            assert!(q.iter().all(|&q| q != -128), "{isa:?}: input {x}");
        }
    }
}

#[test]
fn expert_activation_refuses_partial_blocks_and_missing_isas() {
    let x = [1f32; 48];
    let run = |isa, n: usize| expert_swiglu_quant(isa, &x[..n], &x[..n]);
    assert_eq!(run(Isa::Scalar, 48), Err(Status::Invalid));
    assert_eq!(run(Isa::Reference, 32), Err(Status::Invalid));
    assert_eq!(run(Isa::Scalar, 0), Ok((vec![], vec![])));
    for isa in ISAS.into_iter().filter(|&i| i > best_isa()) {
        assert_eq!(run(isa, 32), Err(Status::Unsupported));
    }
}

// ---- The worker pool.

/// An expert's gate, up and down matrices.
struct Expert {
    w: [Vec<u8>; 3],
    formats: [Format; 3],
}

struct Column {
    xq: Vec<i8>,
    xd: Vec<f32>,
}

/// Five experts, between them with every format in every place, and eight columns, with the outputs
/// of the scalar kernels.
struct PoolData {
    experts: Vec<Expert>,
    columns: Vec<Column>,
    /// Of expert `e` on column `c`, at `5 * c + e`.
    want: Vec<Vec<f32>>,
}

impl PoolData {
    /// Computes the outputs of the first `columns` columns.
    fn new(seed: u64, columns: usize) -> Self {
        let mut rng = Rng(seed);
        let experts: Vec<Expert> = (0..FORMATS.len())
            .map(|e| {
                let formats = [0, 1, 2].map(|m| FORMATS[(e + m) % FORMATS.len()]);
                let mut w =
                    |m: usize, rows, k| matrix(&mut rng, formats[m], rows, k, Scales::Close);
                let w = [
                    w(0, EXPERT_FFN, EXPERT_DIM),
                    w(1, EXPERT_FFN, EXPERT_DIM),
                    w(2, EXPERT_DIM, EXPERT_FFN),
                ];
                Expert { w, formats }
            })
            .collect();
        let columns: Vec<Column> = (0..columns)
            .map(|_| Column {
                xq: random_xq(&mut rng, EXPERT_DIM),
                // Small enough for the activation's scales to stay within fp16.
                xd: random_xd(&mut rng, EXPERT_DIM)
                    .iter()
                    .map(|d| d / 32.0)
                    .collect(),
            })
            .collect();
        let want = columns
            .iter()
            .flat_map(|c| experts.iter().map(|e| scalar_expert(e, c)))
            .collect();
        Self {
            experts,
            columns,
            want,
        }
    }

    fn job(&self, i: usize) -> ExpertJob<'_> {
        let (expert, column) = (&self.experts[i % 5], &self.columns[i / 5]);
        ExpertJob {
            w: [0, 1, 2].map(|m| &expert.w[m][..]),
            formats: expert.formats,
            xq: &column.xq,
            xd: &column.xd,
        }
    }

    /// Runs the (expert, column) pairs `ids` as one batch and compares every output bit.
    fn check(&self, what: &str, pool: &mut ExpertPool, ids: &[usize]) {
        let jobs: Vec<ExpertJob<'_>> = ids.iter().map(|&i| self.job(i)).collect();
        let mut out = vec![f32::NAN; jobs.len() * EXPERT_DIM];
        pool.run(&jobs, &mut out).expect("run");
        for (at, (&i, got)) in ids.iter().zip(out.as_chunks::<EXPERT_DIM>().0).enumerate() {
            let bad = (0..EXPERT_DIM).find(|&r| got[r].to_bits() != self.want[i][r].to_bits());
            assert!(
                bad.is_none(),
                "{what}, {} threads: job {at} of {} (pair {i}) differs first at {bad:?}",
                pool.threads(),
                ids.len(),
            );
        }
    }
}

/// One expert on one column with the scalar kernels, whole matrices at a time.
fn scalar_expert(expert: &Expert, column: &Column) -> Vec<f32> {
    let run = |m: usize, xq: &[i8], xd: &[f32], rows, k| {
        let y = gemv(
            Isa::Scalar,
            expert.formats[m],
            &expert.w[m],
            xq,
            xd,
            rows,
            k,
        );
        y.expect("scalar runs everywhere")
    };
    let gate = run(0, &column.xq, &column.xd, EXPERT_FFN, EXPERT_DIM);
    let up = run(1, &column.xq, &column.xd, EXPERT_FFN, EXPERT_DIM);
    let (q, d) = expert_swiglu_quant(Isa::Scalar, &gate, &up).expect("scalar runs everywhere");
    let out = run(2, &q, &d, EXPERT_DIM, EXPERT_FFN);
    assert!(
        out.iter().all(|v| v.is_finite()) && out.iter().any(|&v| v != 0.0),
        "bad test data: the output is not finite or all zero"
    );
    out
}

/// Runs `f` on a thread of its own, so that a pool that hangs fails the test by name instead of hanging
/// the run. The limit is far above what a busy two-core machine needs.
fn within_limit(what: &str, f: impl FnOnce() + Send + 'static) {
    const LIMIT: Duration = Duration::from_secs(120);
    let (tx, rx) = mpsc::channel();
    let thread = thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    match rx.recv_timeout(LIMIT) {
        Ok(()) => {}
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("{what}: hangs, not done in {LIMIT:?}"),
        // `f` panicked: fail with its message.
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            let panic = thread
                .join()
                .expect_err("only a panic drops the sender early");
            std::panic::resume_unwind(panic);
        }
    }
}

fn all_threads() -> usize {
    thread::available_parallelism().map_or(1, usize::from)
}

#[test]
fn pool_runs_equal_the_scalar_path() {
    within_limit("pool_runs_equal_the_scalar_path", || {
        let data = PoolData::new(20, 8);
        for threads in [1, 2, 4, all_threads()] {
            let mut pool = ExpertPool::new(threads).expect("pool");
            assert!((1..=threads).contains(&pool.threads()));
            pool.begin().expect("begin");
            for n in [1, 2, 3, 8, 40] {
                // From a different pair each time, so that experts, columns and their order vary.
                let ids: Vec<usize> = (0..n).map(|i| (7 * i + n) % 40).collect();
                data.check("between begin and end", &mut pool, &ids);
            }
            data.check("no jobs", &mut pool, &[]);
            pool.end().expect("end");
            data.check("after end", &mut pool, &[3, 9]);
        }
    });
}

/// Back-to-back batches of changing size: a worker that comes late to one batch must do no harm to the
/// next.
#[test]
fn pool_runs_in_a_row_keep_apart() {
    within_limit("pool_runs_in_a_row_keep_apart", || {
        let data = PoolData::new(21, 2);
        let mut rng = Rng(22);
        for threads in [2, 4] {
            let mut pool = ExpertPool::new(threads).expect("pool");
            pool.begin().expect("begin");
            for _ in 0..150 {
                let n = rng.below(5) as usize;
                let ids: Vec<usize> = (0..n).map(|_| rng.below(10) as usize).collect();
                data.check("in a row", &mut pool, &ids);
            }
        }
    });
}

/// One `end` is enough after any number of `begin`s.
#[test]
fn pool_survives_1000_cycles() {
    within_limit("pool_survives_1000_cycles", || {
        let data = PoolData::new(23, 1);
        let mut pool = ExpertPool::new(4).expect("pool");
        for i in 0..1000 {
            // An end without a begin and a second begin change nothing.
            if i % 3 == 0 {
                pool.end().expect("end without begin");
            }
            pool.begin().expect("begin");
            if i % 2 == 0 {
                pool.begin().expect("second begin");
            }
            data.check("cycle", &mut pool, &[i % 5]);
            pool.end().expect("end");
        }
    });
}

/// The floating-point control register of this thread.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod float_env {
    use std::arch::asm;

    /// Round towards zero, and flush subnormals.
    #[cfg(target_arch = "x86_64")]
    pub const ODD: u64 = 0x1F80 | 0x6000 | 0x8040;
    #[cfg(target_arch = "aarch64")]
    pub const ODD: u64 = 0b11 << 22 | 1 << 24;

    pub fn get() -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            let mut value = 0u32;
            // SAFETY: stores MXCSR in `value`.
            unsafe { asm!("stmxcsr [{}]", in(reg) &mut value, options(nostack)) };
            u64::from(value)
        }
        #[cfg(target_arch = "aarch64")]
        {
            let value: u64;
            // SAFETY: only reads FPCR.
            unsafe { asm!("mrs {}, fpcr", out(reg) value, options(nomem, nostack)) };
            value
        }
    }

    /// # Safety
    /// Rust code assumes the default environment: compute nothing in floats until it is back.
    pub unsafe fn set(value: u64) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `value` came from `get` or is `ODD`, both valid for MXCSR.
        unsafe {
            asm!("ldmxcsr [{}]", in(reg) &(value as u32), options(nostack))
        };
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `value` came from `get` or is `ODD`, both valid for FPCR.
        unsafe {
            asm!("msr fpcr, {}", in(reg) value, options(nostack))
        };
    }
}

/// On some systems (Linux) a new thread inherits the floating-point environment of its creator. The
/// workers must not, or the bits would depend on who computes what.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn pool_workers_do_not_inherit_the_float_environment() {
    within_limit("pool_workers_do_not_inherit_the_float_environment", || {
        let data = PoolData::new(24, 2);
        let default = float_env::get();
        // SAFETY: creating the pool computes nothing in floats, and the environment is restored.
        let pool = unsafe {
            float_env::set(float_env::ODD);
            let pool = ExpertPool::new(4);
            float_env::set(default);
            pool
        };
        let mut pool = pool.expect("pool");
        pool.begin().expect("begin");
        for _ in 0..20 {
            data.check("odd creator", &mut pool, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        }
    });
}

/// Destroying a pool takes less than a second in every state it can be in.
#[test]
fn pool_is_destroyed_quickly_in_every_state() {
    type Setup = fn(&mut ExpertPool);
    let states: [(&str, Setup); 6] = [
        ("just started", |_| {}),
        ("parked from the start", |_| {
            thread::sleep(Duration::from_millis(50));
        }),
        ("parked after end", |pool| {
            pool.begin().expect("begin");
            pool.end().expect("end");
            thread::sleep(Duration::from_millis(50));
        }),
        ("right after end", |pool| {
            pool.begin().expect("begin");
            pool.end().expect("end");
        }),
        ("right after begin", |pool| pool.begin().expect("begin")),
        ("spinning", |pool| {
            pool.begin().expect("begin");
            thread::sleep(Duration::from_millis(50));
        }),
    ];
    for (state, setup) in states {
        for _ in 0..5 {
            within_limit(state, move || {
                let mut pool = ExpertPool::new(4).expect("pool");
                setup(&mut pool);
                let start = Instant::now();
                drop(pool);
                let took = start.elapsed();
                assert!(took < Duration::from_secs(1), "{state}: took {took:?}");
            });
        }
    }
}

#[test]
fn pool_refuses_impossible_thread_counts() {
    for threads in [0, 1025, usize::MAX] {
        assert_eq!(ExpertPool::new(threads).err(), Some(Status::Invalid));
    }
}
