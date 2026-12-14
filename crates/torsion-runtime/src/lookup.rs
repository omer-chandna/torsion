//! Prompt lookup: drafts copied from an earlier occurrence of the sequence's current suffix.
//!
//! Ported from `lookup` in qwen-coder-kernel's `qwen35_model.cu` (8461273).

/// The longest `n` in `[n_min, n_max]` such that the last `n` tokens of `h` occur earlier in `h`
/// (an occurrence may overlap the suffix). Returns `(at, n)`, where `at` is the index of the token
/// that followed the most recent such occurrence, or `None` when no suffix of those lengths repeats.
/// `n_min` below 1 counts as 1 (the source's caller clamps it so).
pub fn lookup(h: &[i32], n_min: usize, n_max: usize) -> Option<(usize, usize)> {
    let len = h.len();
    let n_min = n_min.max(1);
    let top = n_max.min(len.checked_sub(1)?);
    let last = h[len - 1];
    for n in (n_min..=top).rev() {
        let suffix = &h[len - n..];
        // Most recent first. Comparing the occurrence's last token first rejects most starts at
        // once; the result is the source's.
        for s in (0..len - n).rev() {
            if h[s + n - 1] == last && h[s..s + n] == *suffix {
                return Some((s + n, n));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The source's loop, written out as it is in C++, for comparing on many histories.
    fn lookup_source(h: &[i32], n_min: i32, n_max: i32) -> (i32, i32) {
        let l = h.len() as i32;
        let mut n = n_max.min(l - 1);
        while n >= n_min {
            let suf = &h[(l - n) as usize..];
            let mut s = l - n - 1;
            while s >= 0 {
                if h[s as usize..(s + n) as usize] == *suf {
                    return (s + n, n);
                }
                s -= 1;
            }
            n -= 1;
        }
        (-1, 0)
    }

    #[test]
    fn equals_the_source_loop_on_small_alphabets() {
        let mut x = 0x2545_f491u32;
        for case in 0..4000 {
            let len = case % 40;
            let vocab = 2 + (case % 5) as u32;
            let h: Vec<i32> = (0..len)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    (x % vocab) as i32
                })
                .collect();
            for (n_min, n_max) in [(2, 6), (1, 3), (3, 3), (2, 1)] {
                let want = match lookup_source(&h, n_min, n_max) {
                    (-1, _) => None,
                    (at, n) => Some((at as usize, n as usize)),
                };
                assert_eq!(
                    lookup(&h, n_min as usize, n_max as usize),
                    want,
                    "{h:?} [{n_min}, {n_max}]"
                );
            }
        }
    }
}
