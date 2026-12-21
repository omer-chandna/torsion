//! `torsion usage`: read `usage.jsonl`, filter by time, and summarize local vs. frontier tokens.

use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clap::Parser;
use serde::Serialize;
use torsion_server::{Agent, Record, Served};

use crate::{paths, table};

#[derive(Clone, Debug)]
struct Since {
    seconds: u64,
    raw: String,
}

fn parse_since_arg(s: &str) -> Result<Since, String> {
    let seconds = parse_since(s)?;
    Ok(Since {
        seconds,
        raw: s.to_string(),
    })
}

/// Show tokens generated locally and sent to frontier models, e.g. `torsion usage --since 7d`.
#[derive(Parser)]
pub struct Args {
    /// Only include requests from the last duration, e.g. `30s`, `15m`, `12h`, `7d`, `2w`.
    #[arg(long, value_parser = parse_since_arg)]
    since: Option<Since>,
    /// Split rows by model name (useful for comparing with Claude Code's `/cost`).
    #[arg(long)]
    models: bool,
    /// Print the summarized rows as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Default, Serialize, PartialEq, Eq, Debug)]
struct Local {
    requests: u64,
    input: u64,
    cache_read: u64,
    output: u64,
}

#[derive(Default, Serialize, PartialEq, Eq, Debug)]
struct Frontier {
    requests: u64,
    input: u64,
    cache_read: u64,
    cache_write: u64,
    output: u64,
}

#[derive(Serialize, PartialEq, Eq, Debug)]
struct Row {
    agent: Agent,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    local: Local,
    frontier: Option<Frontier>,
}

fn parse_since(s: &str) -> Result<u64, String> {
    let err = || {
        format!(
            "invalid duration '{s}'; use a positive number followed by s, m, h, d or w (e.g. 7d, 12h)"
        )
    };
    let (digits, unit) = s
        .len()
        .checked_sub(1)
        .and_then(|i| s.split_at_checked(i))
        .ok_or_else(err)?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(err());
    }
    let n: u64 = digits.parse().map_err(|_| err())?;
    let mult: u64 = match unit {
        "s" => 1,
        "m" => 60,
        "h" => 3600,
        "d" => 86_400,
        "w" => 7 * 86_400,
        _ => return Err(err()),
    };
    n.checked_mul(mult).ok_or_else(err)
}

fn agent_rank(a: Agent) -> u8 {
    match a {
        Agent::ClaudeCode => 0,
        Agent::Opencode => 1,
        Agent::Codex => 2,
        Agent::Other => 3,
    }
}

fn agent_label(a: Agent) -> &'static str {
    match a {
        Agent::ClaudeCode => "claude-code",
        Agent::Opencode => "opencode",
        Agent::Codex => "codex",
        Agent::Other => "other",
    }
}

fn sum(text: &str, since: Option<u64>, now: u64, by_model: bool) -> Vec<Row> {
    let cutoff = since.map(|secs| now.saturating_sub(secs));
    let mut groups: BTreeMap<(u8, String), Row> = BTreeMap::new();
    for line in text.lines() {
        let Ok(r) = serde_json::from_str::<Record>(line) else {
            continue;
        };
        if let Some(min_ts) = cutoff
            && r.ts < min_ts
        {
            continue;
        }
        let model_key = if by_model {
            r.model.clone()
        } else {
            String::new()
        };
        let row = groups
            .entry((agent_rank(r.agent), model_key))
            .or_insert_with(|| Row {
                agent: r.agent,
                model: by_model.then(|| r.model.clone()),
                local: Local::default(),
                frontier: None,
            });
        match r.served {
            Served::Local => {
                row.local.requests += 1;
                row.local.input += r.input;
                row.local.cache_read += r.cache_read;
                row.local.output += r.output;
            }
            Served::Upstream => {
                let f = row.frontier.get_or_insert_with(Frontier::default);
                f.requests += 1;
                f.input += r.input;
                f.cache_read += r.cache_read;
                f.cache_write += r.cache_write;
                f.output += r.output;
            }
        }
    }
    groups.into_values().collect()
}

fn count(n: u64) -> String {
    if n >= 1_000_000_000 {
        return format!("{:.1}B", n as f64 / 1e9);
    }
    if n >= 1_000_000 {
        return format!("{:.1}M", n as f64 / 1e6);
    }
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        let rem = s.len() - i;
        if i > 0 && rem.is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn render_table(rows: &[Row], by_model: bool) -> String {
    let mut table_rows = Vec::with_capacity(rows.len());
    for r in rows {
        let mut cells = Vec::with_capacity(if by_model { 8 } else { 7 });
        cells.push(agent_label(r.agent).to_string());
        if by_model {
            cells.push(r.model.clone().unwrap_or_default());
        }
        cells.push(count(r.local.output));
        cells.push(count(r.local.input));
        cells.push(count(r.local.cache_read));
        match &r.frontier {
            Some(f) => {
                cells.push(count(f.output));
                cells.push(count(f.input + f.cache_write));
                cells.push(count(f.cache_read));
            }
            None => {
                cells.push("-".to_string());
                cells.push("-".to_string());
                cells.push("-".to_string());
            }
        }
        table_rows.push(cells);
    }
    if by_model {
        table::render(
            &[
                "AGENT",
                "MODEL",
                "LOCAL OUT",
                "LOCAL IN",
                "LOCAL CACHED",
                "FRONTIER OUT",
                "FRONTIER IN",
                "FRONTIER CACHED",
            ],
            &table_rows,
        )
    } else {
        table::render(
            &[
                "AGENT",
                "LOCAL OUT",
                "LOCAL IN",
                "LOCAL CACHED",
                "FRONTIER OUT",
                "FRONTIER IN",
                "FRONTIER CACHED",
            ],
            &table_rows,
        )
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub fn run(args: Args) -> Result<()> {
    let path = paths::usage_path();
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let since_secs = args.since.as_ref().map(|s| s.seconds);
    let rows = sum(&text, since_secs, now_unix(), args.models);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    if rows.is_empty() {
        match &args.since {
            Some(s) => println!("no usage recorded in the last {}", s.raw),
            None => println!("no usage recorded"),
        }
        return Ok(());
    }
    print!("{}", render_table(&rows, args.models));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(ts: u64, agent: Agent, model: &str, served: Served, counts: [u64; 4]) -> String {
        let [input, cache_read, cache_write, output] = counts;
        serde_json::to_string(&Record {
            ts,
            agent,
            model: model.to_string(),
            served,
            input,
            cache_read,
            cache_write,
            output,
        })
        .unwrap()
    }

    #[test]
    fn since_accepts_units_and_refuses_the_rest() {
        assert_eq!(parse_since("30s"), Ok(30));
        assert_eq!(parse_since("15m"), Ok(15 * 60));
        assert_eq!(parse_since("12h"), Ok(12 * 3600));
        assert_eq!(parse_since("7d"), Ok(7 * 86_400));
        assert_eq!(parse_since("2w"), Ok(2 * 7 * 86_400));
        for bad in ["", "7", "d", "-1d", "7y", "1.5d", "abc"] {
            let err = parse_since(bad).unwrap_err();
            assert!(err.contains("s, m, h, d or w"), "{bad}: {err}");
        }
    }

    #[test]
    fn sum_groups_by_agent_and_filters_by_time() {
        let now = 1_000_000;
        let text = [
            line(
                now - 100,
                Agent::ClaudeCode,
                "qwen35",
                Served::Local,
                [100, 50, 0, 40],
            ),
            line(
                now - 50,
                Agent::ClaudeCode,
                "claude-opus",
                Served::Upstream,
                [20, 500, 30, 15],
            ),
            line(
                now - 10,
                Agent::Opencode,
                "qwen35",
                Served::Local,
                [200, 0, 0, 80],
            ),
            // Too old for --since 1h (3600s)
            line(
                now - 10_000,
                Agent::Other,
                "qwen35",
                Served::Local,
                [999, 0, 0, 999],
            ),
        ]
        .join("\n");

        let rows = sum(&text, Some(3600), now, false);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].agent, Agent::ClaudeCode);
        assert_eq!(rows[0].model, None);
        assert_eq!(
            rows[0].local,
            Local {
                requests: 1,
                input: 100,
                cache_read: 50,
                output: 40,
            }
        );
        assert_eq!(
            rows[0].frontier,
            Some(Frontier {
                requests: 1,
                input: 20,
                cache_read: 500,
                cache_write: 30,
                output: 15,
            })
        );
        assert_eq!(rows[1].agent, Agent::Opencode);
        assert_eq!(rows[1].frontier, None);
        assert_eq!(rows[1].local.output, 80);
    }

    #[test]
    fn models_split_rows_by_model() {
        let now = 1_000_000;
        let text = [
            line(
                now - 10,
                Agent::ClaudeCode,
                "claude-opus",
                Served::Upstream,
                [10, 100, 5, 20],
            ),
            line(
                now - 5,
                Agent::ClaudeCode,
                "claude-sonnet",
                Served::Upstream,
                [30, 200, 15, 40],
            ),
        ]
        .join("\n");

        let combined = sum(&text, None, now, false);
        assert_eq!(combined.len(), 1);
        let split = sum(&text, None, now, true);
        assert_eq!(split.len(), 2);
        assert_eq!(split[0].model.as_deref(), Some("claude-opus"));
        assert_eq!(split[1].model.as_deref(), Some("claude-sonnet"));

        let f_all = combined[0].frontier.as_ref().unwrap();
        let f0 = split[0].frontier.as_ref().unwrap();
        let f1 = split[1].frontier.as_ref().unwrap();
        assert_eq!(f_all.input, f0.input + f1.input);
        assert_eq!(f_all.cache_read, f0.cache_read + f1.cache_read);
        assert_eq!(f_all.cache_write, f0.cache_write + f1.cache_write);
        assert_eq!(f_all.output, f0.output + f1.output);
    }

    #[test]
    fn in_and_cached_columns_split_cache_hits() {
        let now = 1_000_000;
        let text = line(
            now,
            Agent::ClaudeCode,
            "claude-opus",
            Served::Upstream,
            [10, 1000, 50, 7],
        );
        let rows = sum(&text, None, now, false);
        let rendered = render_table(&rows, false);
        let data_line = rendered.lines().nth(1).unwrap();
        let cols: Vec<&str> = data_line.split_whitespace().collect();
        // AGENT LOCAL_OUT LOCAL_IN LOCAL_CACHED FRONTIER_OUT FRONTIER_IN FRONTIER_CACHED
        assert_eq!(cols, ["claude-code", "0", "0", "0", "7", "60", "1,000"]);
    }

    #[test]
    fn usage_skips_lines_it_cannot_read() {
        let now = 1_000_000;
        let good1 = line(now, Agent::ClaudeCode, "m", Served::Local, [10, 0, 0, 5]);
        let good2 = line(now, Agent::ClaudeCode, "m", Served::Local, [20, 0, 0, 7]);
        let text = [
            good1,
            "{\"ts\":1,\"agent\":\"claude-co".to_string(),
            "{}".to_string(),
            r#"{"ts":1,"agent":"future-agent","model":"m","served":"local","input":1,"cache_read":0,"cache_write":0,"output":1}"#.to_string(),
            good2,
        ]
        .join("\n");
        let rows = sum(&text, None, now, false);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].local.requests, 2);
        assert_eq!(rows[0].local.input, 30);
        assert_eq!(rows[0].local.output, 12);
    }

    #[test]
    fn counts_read_like_the_spec() {
        assert_eq!(count(0), "0");
        assert_eq!(count(999), "999");
        assert_eq!(count(1_000), "1,000");
        assert_eq!(count(412_880), "412,880");
        assert_eq!(count(3_100_000), "3.1M");
        assert_eq!(count(1_250_000_000), "1.2B");
    }
}
