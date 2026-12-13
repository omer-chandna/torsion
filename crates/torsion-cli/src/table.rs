//! Plain left-aligned text tables.

/// Renders `headers` and `rows` with two spaces between columns and no trailing blanks.
pub fn render(headers: &[&str], rows: &[Vec<String>]) -> String {
    let mut widths: Vec<usize> = headers.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.chars().count());
        }
    }
    let line = |cells: &mut dyn Iterator<Item = &str>| {
        let mut s = String::new();
        for (cell, w) in cells.zip(&widths) {
            s.push_str(cell);
            s.push_str(&" ".repeat(w - cell.chars().count() + 2));
        }
        s.truncate(s.trim_end().len());
        s.push('\n');
        s
    };
    let mut out = line(&mut headers.iter().copied());
    for row in rows {
        out.push_str(&line(&mut row.iter().map(String::as_str)));
    }
    out
}

/// Decimal gigabytes with one decimal, for example `51.0G`.
pub fn size_g(bytes: u64) -> String {
    format!("{:.1}G", bytes as f64 / 1e9)
}

/// `1M` for a whole number of mebi-tokens, else `<n>K` (`c / 1024`).
pub fn context(c: u64) -> String {
    const MI: u64 = 1 << 20;
    if c >= MI && c.is_multiple_of(MI) {
        format!("{}M", c / MI)
    } else {
        format!("{}K", c / 1024)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_formats() {
        assert_eq!(context(32_768), "32K");
        assert_eq!(context(262_144), "256K");
        assert_eq!(context(1_048_576), "1M");
        assert_eq!(context(2_097_152), "2M");
    }

    #[test]
    fn size_has_one_decimal() {
        assert_eq!(size_g(51_000_000_000), "51.0G");
    }

    #[test]
    fn columns_align_and_trailing_space_is_trimmed() {
        let t = render(&["A", "BB"], &[vec!["xxx".into(), "y".into()]]);
        assert_eq!(t, "A    BB\nxxx  y\n");
    }
}
