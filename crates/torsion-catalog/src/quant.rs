const ORDER: &[&str] = &[
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "Q2_K", "Q3_K_S", "IQ3_XXS", "IQ3_S",
    "Q3_K_M", "Q3_K_L", "IQ4_XS", "IQ4_NL", "Q4_0", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K",
    "Q8_0", "BF16", "F16", "F32",
];

/// Uppercase and strip a leading `UD-`.
pub fn normalize_quant(s: &str) -> String {
    let u = s.trim().to_ascii_uppercase();
    u.strip_prefix("UD-").map(str::to_string).unwrap_or(u)
}

/// Position of a quant in the bits ordering; `None` for unknown quants.
pub fn quant_rank(s: &str) -> Option<u32> {
    let n = normalize_quant(s);
    ORDER.iter().position(|q| *q == n).map(|i| i as u32)
}

/// The quant names Torsion can order, from fewest to most bits.
pub fn known_quants() -> &'static [&'static str] {
    ORDER
}
