//! The CPU expert kernels (`native/cpu/`) against the scalar reference
//! `native/core/ref/quant_ref.cpp`, which the GPU kernels equal bit for bit. Every instruction set
//! this CPU has is checked; no GPU needed.

use std::io::Write as _;
use std::sync::Once;

use torsion_sys::cpu::{Format, Isa, best_isa, gemv};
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

/// `rows * k` weights: random bytes, with the blocks' fp16 fields drawn from `scales`.
fn weights(rng: &mut Rng, format: Format, k: usize, scales: Scales) -> Vec<u8> {
    let mut w: Vec<u8> = (0..ROWS * format.row_bytes(k))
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
