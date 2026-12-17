//! A marked block of text that `torsion connect` owns inside a user's instructions file
//! (`CLAUDE.md`, `AGENTS.md`). Each agent has its own markers, so two agents' blocks never collide.

/// Puts `body` between the agent's markers in `text`: in place if the block exists, else appended after a blank
/// line. Uses the file's line ending (CRLF if it has any).
pub fn upsert(text: &str, agent: &str, body: &str) -> String {
    let nl = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut block = begin(agent);
    block.push_str(nl);
    for line in body.strip_suffix('\n').unwrap_or(body).split('\n') {
        block.push_str(line.strip_suffix('\r').unwrap_or(line));
        block.push_str(nl);
    }
    block.push_str(&end(agent));
    block.push_str(nl);
    if let Some((start, stop)) = span(text, agent) {
        return format!("{}{block}{}", &text[..start], &text[stop..]);
    }
    if text.is_empty() {
        return block;
    }
    let mut out = text.to_string();
    if !out.ends_with('\n') {
        out.push_str(nl);
    }
    out.push_str(nl);
    out.push_str(&block);
    out
}

/// `text` without the agent's block and the separator [`upsert`] added before it; `None` without a block.
pub fn remove(text: &str, agent: &str) -> Option<String> {
    let (start, stop) = span(text, agent)?;
    let before = &text[..start];
    let before = before
        .strip_suffix("\r\n")
        .or_else(|| before.strip_suffix('\n'))
        .unwrap_or(before);
    Some(format!("{before}{}", &text[stop..]))
}

/// The agent's begin marker is there but its end marker is not: the block cannot be found safely.
pub fn damaged(text: &str, agent: &str) -> bool {
    text.contains(&begin(agent)) && span(text, agent).is_none()
}

fn begin(agent: &str) -> String {
    format!("<!-- torsion-connect:begin {agent} -->")
}

fn end(agent: &str) -> String {
    format!("<!-- torsion-connect:end {agent} -->")
}

/// Byte range of the agent's block: from its begin marker to the end of its end marker's line.
fn span(text: &str, agent: &str) -> Option<(usize, usize)> {
    let start = text.find(&begin(agent))?;
    let end_marker = end(agent);
    let end_at = start + text[start..].find(&end_marker)? + end_marker.len();
    let stop = if text[end_at..].starts_with("\r\n") {
        end_at + 2
    } else if text[end_at..].starts_with('\n') {
        end_at + 1
    } else {
        end_at
    };
    Some((start, stop))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_appends_after_a_blank_line() {
        let out = upsert("# Mine\n", "opencode", "Delegate.\n");
        assert_eq!(
            out,
            "# Mine\n\n<!-- torsion-connect:begin opencode -->\nDelegate.\n<!-- torsion-connect:end opencode -->\n"
        );
    }

    #[test]
    fn block_replaces_in_place() {
        let once = upsert("a\n", "opencode", "one\n");
        let twice = upsert(&format!("{once}b\n"), "opencode", "two\n");
        assert_eq!(
            twice,
            "a\n\n<!-- torsion-connect:begin opencode -->\ntwo\n<!-- torsion-connect:end opencode -->\nb\n"
        );
    }

    #[test]
    fn block_upsert_crlf_and_no_trailing_newline() {
        let out = upsert("x\r\ny", "opencode", "b\n");
        assert_eq!(
            out,
            "x\r\ny\r\n\r\n<!-- torsion-connect:begin opencode -->\r\nb\r\n<!-- torsion-connect:end opencode -->\r\n"
        );
    }

    #[test]
    fn block_into_empty_file_has_no_leading_blank() {
        assert_eq!(
            upsert("", "opencode", "b\n"),
            "<!-- torsion-connect:begin opencode -->\nb\n<!-- torsion-connect:end opencode -->\n"
        );
    }

    #[test]
    fn blocks_of_two_agents_are_independent() {
        let t = upsert(&upsert("", "opencode", "o\n"), "claude-code", "c\n");
        let t = remove(&t, "opencode").unwrap();
        assert!(
            t.contains("begin claude-code") && !t.contains("begin opencode"),
            "{t}"
        );
    }

    #[test]
    fn remove_takes_the_separator_it_added() {
        assert_eq!(
            remove(&upsert("# Mine\n", "opencode", "b\n"), "opencode").unwrap(),
            "# Mine\n"
        );
        assert_eq!(
            remove(&upsert("", "opencode", "b\n"), "opencode").unwrap(),
            ""
        );
        assert_eq!(remove("no block\n", "opencode"), None);
    }

    #[test]
    fn a_body_without_a_final_newline_gets_one() {
        assert_eq!(
            upsert("", "opencode", "b"),
            "<!-- torsion-connect:begin opencode -->\nb\n<!-- torsion-connect:end opencode -->\n"
        );
    }
}
