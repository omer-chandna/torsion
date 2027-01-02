//! `hyperburn conversations`: list or delete conversations kept on the SSD (`serve.keep_ssd`).

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clap::Parser;
use hyperburn_runtime::kept_files::{clear_dir, list_dir};

use crate::{paths, table};

#[derive(Parser)]
#[command(
    about = "List or delete conversations kept on the SSD (`serve.keep_ssd`).",
    long_about = "List or delete conversations kept on the SSD (`serve.keep_ssd` / `hyperburn serve --keep-ssd`).\n\n\
                  When enabled, kept conversations are stored unencrypted in a folder readable only by this user \
                  (`conversations/` in Hyperburn's local data directory). Run `hyperburn conversations --clear` to \
                  delete all of them."
)]
pub struct Args {
    /// Delete all kept conversations on the SSD.
    #[arg(long)]
    clear: bool,
}

pub fn run(args: Args) -> Result<()> {
    let dir = paths::conversations_dir();
    if args.clear {
        let rep = clear_dir(&dir)
            .with_context(|| format!("clearing kept conversations in {}", dir.display()))?;
        if rep.removed_count == 0 && rep.removed_bytes == 0 {
            println!("no kept conversations to delete");
        } else {
            println!(
                "deleted {} kept conversation{} ({})",
                rep.removed_count,
                plural(rep.removed_count),
                format_bytes(rep.removed_bytes)
            );
        }
        return Ok(());
    }
    print!("{}", render_list(&dir, now_unix())?);
    Ok(())
}

fn render_list(dir: &Path, now: u64) -> Result<String> {
    let summary = list_dir(dir)
        .with_context(|| format!("reading kept conversations in {}", dir.display()))?;
    if summary.conversations.is_empty() {
        return Ok(format!(
            "0 kept conversations ({})\nfolder: {}\n",
            format_bytes(summary.total_bytes),
            dir.display()
        ));
    }
    let count = summary.conversations.len();
    let newest = summary
        .conversations
        .iter()
        .map(|c| c.used_unix)
        .max()
        .unwrap_or(now);
    let oldest = summary
        .conversations
        .iter()
        .map(|c| c.used_unix)
        .min()
        .unwrap_or(now);
    let mut out = format!(
        "{count} kept conversation{}, {} total (newest {}, oldest {})\nfolder: {}\n\n",
        plural(count),
        format_bytes(summary.total_bytes),
        format_age(now.saturating_sub(newest)),
        format_age(now.saturating_sub(oldest)),
        dir.display()
    );
    let rows: Vec<Vec<String>> = summary
        .conversations
        .iter()
        .map(|c| {
            vec![
                c.id.clone(),
                c.tokens.to_string(),
                format_bytes(c.bytes),
                format_age(now.saturating_sub(c.used_unix)),
            ]
        })
        .collect();
    out.push_str(&table::render(&["ID", "TOKENS", "SIZE", "AGE"], &rows));
    Ok(out)
}

fn plural(n: usize) -> &'static str {
    if n == 1 { "" } else { "s" }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1_000.0;
    const MB: f64 = 1_000_000.0;
    const GB: f64 = 1_000_000_000.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

fn format_age(secs: u64) -> String {
    if secs < 60 {
        format!("{secs}s ago")
    } else if secs < 3600 {
        format!("{}m ago", secs / 60)
    } else if secs < 86_400 {
        format!("{}h ago", secs / 3600)
    } else {
        format!("{}d ago", secs / 86_400)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatting_sizes_and_ages() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(950), "950 B");
        assert_eq!(format_bytes(12_300), "12.3 KB");
        assert_eq!(format_bytes(180_500_000), "180.5 MB");
        assert_eq!(format_bytes(2_400_000_000), "2.4 GB");
        assert_eq!(format_age(0), "0s ago");
        assert_eq!(format_age(45), "45s ago");
        assert_eq!(format_age(125), "2m ago");
        assert_eq!(format_age(7200), "2h ago");
        assert_eq!(format_age(172_800), "2d ago");
    }

    #[test]
    fn missing_dir_reports_zero_without_creating_it() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("conversations");
        let text = render_list(&dir, 1000).unwrap();
        assert!(text.contains("0 kept conversations (0 B)"), "{text}");
        assert!(!dir.exists());
    }
}
