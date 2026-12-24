# Agent connect C0–C1 (spike, connect core, OpenCode) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the C0 protocol spike, then ship `torsion connect opencode` (with `--undo` and `--status`): it adds
Torsion as an OpenCode provider, installs the `torsion-coder` subagent and the delegation block, and can undo all of
it byte-for-byte.

**Architecture:** A new `connect` module in `torsion-cli`. Each agent target turns settings into a list of `Edit`s
(whole file, one JSON/JSONC member, one marked text block). A `Store` under Torsion's data directory applies the
edits, keeps one backup per connected agent with SHA-256s of what it wrote, and undoes them. The server is not
touched in this plan; OpenCode talks to the existing Chat Completions API.

**Tech Stack:** Rust 2024, clap 4, `jsonc-parser` 0.34 (features `cst`, `serde_json`) for comment-preserving
JSONC edits, `sha2` 0.10, `serde_json`; tests with `tempfile`, `assert_cmd`.

**Spec:** `docs/specs/2026-12-16-agent-connect-design.md` (phases C0 and C1 of its section 7). C2 (Anthropic front
door, pass-through, `torsion connect claude-code`) and C3 (usage) get their own plans once C0's findings are in the
spec, because those findings may change them.

## Global Constraints

- Feature branch, one concern per commit, PR into `main`, CI green (`cargo fmt --all --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` on ubuntu, windows, macos).
- Commits carry no AI co-author trailers.
- No network access from `torsion connect` except a TCP connect to `127.0.0.1:<port>` to see whether
  `torsion serve` is up.
- Connect never silently overwrites the user's settings: a value it would change that it did not write is a
  conflict, refused unless `--force`.
- Connect → `--undo` leaves every touched file byte-identical to before (or absent, if it did not exist), unless
  the user edited it after connect: then undo takes out only Torsion's own members and block and keeps the
  user's edit, and a file whose Torsion part the user changed is left alone and reported (ruling, Task 3).
- Paths with spaces and non-ASCII letters work (CLI tests already use a `TORSION_HOME` named `Torsion Hé`).
- Torsion data layout (main spec, `paths.rs`): the connect store lives on the data side, `<data>/connect`
  (`~/.torsion/connect`; `%LOCALAPPDATA%\torsion\connect` on Windows; `$TORSION_HOME/connect`).

## Review Focus

1. A user's `opencode.jsonc` full of comments and trailing commas: connect must keep every comment, and undo must
   restore the file byte-identical. → Task 2 `jsonc_set_keeps_comments`, Task 5 `connect_undo_jsonc_roundtrip`.
2. The user edits `torsion-coder.md` (or the provider entry) after connecting, then runs `--undo`: their edit must
   survive and the rest is still undone. → Task 3 `undo_keeps_a_file_the_user_changed`.
3. Connecting again with a different `--model`: files update in place, still one backup, and undo returns to the
   state before the *first* connect. → Task 3 `reconnect_updates_in_place_and_undo_returns_to_original`.
4. A folder with `CLAUDE.md` but no `AGENTS.md`: OpenCode reads `CLAUDE.md` only when `AGENTS.md` is absent, so
   creating `AGENTS.md` would silently hide the user's `CLAUDE.md`. The block goes into the file OpenCode already
   reads. → Task 4 `block_goes_where_opencode_already_reads`.
5. Instruction files with CRLF line endings or no trailing newline: the block uses the file's line ending, and undo
   is byte-identical. → Task 2 `block_upsert_crlf_and_no_trailing_newline`, Task 3 `undo_is_byte_identical`.

---

### Task 1: C0 spike — protocol checks in the dev container

Throwaway: scripts live in the scratch directory and are not committed. Only the findings are committed.

**Files:**
- Modify: `docs/specs/2026-12-16-agent-connect-design.md` (new section 10, "Spike findings")
- Create: `docs/perf/2026-12-agent-connect-live-checklist.md`

**Interfaces:**
- Produces: findings that C2's plan and Tasks 4–5 rely on: OpenCode's provider/agent format accepted as written in
  Task 4, and the Claude Code facts listed in step 4.

- [ ] **Step 1: Fake OpenAI-compatible server.** A ~100-line Python `http.server` script that answers
  `GET /v1/models` and `POST /v1/chat/completions` (streaming SSE, and one scripted tool call), logs each request's
  path, `model`, `max_tokens`/`max_completion_tokens` and header names (never values) to a file, on two ports
  (`:9001` = "frontier", `:9002` = "torsion").
- [ ] **Step 2: OpenCode.** `npm i -g opencode-ai` (1.19.x). Write a temp `HOME` with
  `~/.config/opencode/opencode.json` defining providers `frontier` (port 9001) and `torsion` (port 9002, exactly the
  entry Task 4 writes, model id `qwen35-9b:q4_k_m` to exercise `:` in an id), an agent file
  `~/.config/opencode/agents/torsion-coder.md` exactly as Task 4 renders it, and a primary model on `frontier`.
  Script the frontier fake to call the subagent tool for `torsion-coder`. Run `opencode run "<task>"`.
  Expected: the coder's requests arrive on :9002 with `model: qwen35-9b:q4_k_m`; the primary's on :9001. Record:
  whether the provider works without any API key env var, the `max_tokens` field name and value sent, whether a
  missing `name` or `limit` changes anything, and whether `"providers"`/`"package"`/`"settings"` are accepted (vs
  the README's older `"provider"`/`"npm"`/`"options"`).
- [ ] **Step 3: Claude Code (installed here, 2.1.x).** Same approach with a fake Anthropic Messages server
  (`/v1/messages` streaming `message_start` … `message_stop`, plus `HEAD /api/hello`, `/v1/messages/count_tokens`),
  `ANTHROPIC_BASE_URL=http://127.0.0.1:9003`, `ANTHROPIC_API_KEY=dummy`, an agent file
  `~/.claude/agents/torsion-coder.md` with `model: qwen35-9b:q4_k_m`, and the main model scripted to delegate to it.
  Run `claude -p "<task>"`. Record:
  (a) whether the subagent's requests carry `model: qwen35-9b:q4_k_m` (unknown id accepted);
  (b) the `max_tokens` the subagent sends;
  (c) with `CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768`, whether the subagent's request sizes stay under it and whether
  the main model's are unaffected;
  (d) answer one subagent request with 400 `{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 40000 tokens > 32768 maximum"}}`
  and record whether Claude Code compacts and retries;
  (e) every path and header name Claude Code sends to the base URL;
  (f) which features Claude Code turns off for a non-Anthropic base URL (search the installed package for checks on
  the base URL, e.g. tool search), and the env settings that turn each back on.
- [ ] **Step 4: Write the findings** as section 10 of the spec: one subsection per agent, each fact with the
  command that showed it. If (a) fails, state the fallback the spec names (`ANTHROPIC_DEFAULT_HAIKU_MODEL`) as
  the C2 route. If an OpenCode format assumption in Task 4 is wrong, fix Task 4's values in this plan in the same
  commit.
- [ ] **Step 5: Write the live checklist** `docs/perf/2026-12-agent-connect-live-checklist.md`: what the author
  runs on their machine for C1's and C2's live gates (model, `torsion serve --ctx`, the success-criteria task, the
  baseline run with the coder disconnected, what to record), with blanks for the results.
- [ ] **Step 6: Commit**

```bash
git add docs/specs/2026-12-16-agent-connect-design.md docs/perf/2026-12-agent-connect-live-checklist.md docs/plans/2026-12-16-c0-c1-connect-opencode.md
git commit -m "docs(spec): connect spike findings for OpenCode and Claude Code, and the live checklist"
```

### Task 2: Text editors — marked blocks and JSONC members

Pure functions on strings; no I/O.

**Files:**
- Create: `crates/torsion-cli/src/connect/mod.rs` (module root; declares the submodules of Tasks 2–4)
- Create: `crates/torsion-cli/src/connect/block.rs`
- Create: `crates/torsion-cli/src/connect/jsonc.rs`
- Modify: `crates/torsion-cli/src/main.rs` (`mod connect;`)
- Modify: `crates/torsion-cli/Cargo.toml` (add `jsonc-parser = { version = "0.34", features = ["cst", "serde_json"] }`)

**Interfaces:**
- Produces:
  - `block::upsert(text: &str, agent: &str, body: &str) -> String`
  - `block::remove(text: &str, agent: &str) -> Option<String>` (None when the file has no block for `agent`)
  - `block::BEGIN` / `END` formats: `<!-- torsion-connect:begin {agent} -->` and `<!-- torsion-connect:end {agent} -->`
  - `jsonc::get(text: &str, keys: &[&str]) -> Result<Option<serde_json::Value>, String>`
  - `jsonc::set(text: &str, keys: &[&str], value: &serde_json::Value) -> Result<String, String>`
    (empty or whitespace-only `text` is treated as `{}`; missing parent objects are created; error text names
    the problem, e.g. "`provider` is not an object")

- [ ] **Step 1: Write the failing tests** (in each file's `#[cfg(test)] mod tests`)

```rust
// block.rs
#[test] fn block_appends_after_a_blank_line() {
    let out = upsert("# Mine\n", "opencode", "Delegate.\n");
    assert_eq!(out, "# Mine\n\n<!-- torsion-connect:begin opencode -->\nDelegate.\n<!-- torsion-connect:end opencode -->\n");
}
#[test] fn block_replaces_in_place() {
    let once = upsert("a\n", "opencode", "one\n");
    let twice = upsert(&format!("{once}b\n"), "opencode", "two\n");
    assert_eq!(twice, "a\n\n<!-- torsion-connect:begin opencode -->\ntwo\n<!-- torsion-connect:end opencode -->\nb\n");
}
#[test] fn block_upsert_crlf_and_no_trailing_newline() {
    let out = upsert("x\r\ny", "opencode", "b\n");
    assert_eq!(out, "x\r\ny\r\n\r\n<!-- torsion-connect:begin opencode -->\r\nb\r\n<!-- torsion-connect:end opencode -->\r\n");
}
#[test] fn block_into_empty_file_has_no_leading_blank() {
    assert_eq!(upsert("", "opencode", "b\n"), "<!-- torsion-connect:begin opencode -->\nb\n<!-- torsion-connect:end opencode -->\n");
}
#[test] fn blocks_of_two_agents_are_independent() {
    let t = upsert(&upsert("", "opencode", "o\n"), "claude-code", "c\n");
    let t = remove(&t, "opencode").unwrap();
    assert!(t.contains("begin claude-code") && !t.contains("begin opencode"));
}
#[test] fn remove_takes_the_separator_it_added() {
    assert_eq!(remove(&upsert("# Mine\n", "opencode", "b\n"), "opencode").unwrap(), "# Mine\n");
    assert_eq!(remove("no block\n", "opencode"), None);
}

// jsonc.rs
#[test] fn jsonc_set_keeps_comments() {
    let src = "{\n  // my theme\n  \"theme\": \"dark\", /* keep */\n}\n";
    let out = set(src, &["provider", "torsion"], &serde_json::json!({"name": "Torsion"})).unwrap();
    assert!(out.contains("// my theme") && out.contains("/* keep */"));
    assert_eq!(get(&out, &["provider", "torsion", "name"]).unwrap(), Some(serde_json::json!("Torsion")));
    assert_eq!(get(&out, &["theme"]).unwrap(), Some(serde_json::json!("dark")));
}
#[test] fn jsonc_set_replaces_an_existing_member() { /* set twice with different values; get returns the second */ }
#[test] fn jsonc_set_on_empty_text_creates_an_object() { /* set("", ["a","b"], 1) then get == Some(1) */ }
#[test] fn jsonc_set_refuses_a_non_object_parent() {
    assert!(set("{\"provider\": 3}", &["provider", "torsion"], &serde_json::json!({})).unwrap_err().contains("provider"));
}
#[test] fn jsonc_get_on_invalid_text_is_an_error() { assert!(get("{", &["a"]).is_err()); }
```

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -p torsion-cli connect::`
Expected: compile errors for the missing functions.

- [ ] **Step 3: Implement** `block.rs` (line ending = `"\r\n"` if `text` contains one, else `"\n"`; separator =
  a line ending if `text` is non-empty and does not end with one, then one blank line; `remove` deletes the block
  and exactly the separator `upsert` adds) and `jsonc.rs` (jsonc-parser's CST: `CstRootNode::parse`, walk or create
  objects per key, replace or append the member; `get` via `jsonc_parser::parse_to_serde_value`).

- [ ] **Step 4: Run the tests**

Run: `cargo test -p torsion-cli connect::`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/torsion-cli/Cargo.toml Cargo.lock crates/torsion-cli/src/main.rs crates/torsion-cli/src/connect/
git commit -m "feat(connect): marked text blocks and comment-preserving JSONC member edits"
```

### Task 3: The connect store — apply, backup, undo, status

**Files:**
- Create: `crates/torsion-cli/src/connect/store.rs`
- Modify: `crates/torsion-cli/src/connect/mod.rs` (the `Edit` and `Meta` types below)
- Modify: `crates/torsion-cli/src/paths.rs` (`connect` in `Layout`, `pub fn connect_dir() -> PathBuf`, on the data side)
- Modify: `crates/torsion-cli/Cargo.toml` (move `sha2 = "0.10"` into `[dependencies]`)

**Interfaces:**
- Consumes: `block::{upsert, remove}`, `jsonc::{get, set}` (Task 2).
- Produces (in `connect/mod.rs` and `connect/store.rs`):

```rust
pub enum Scope { User { home: PathBuf }, Project { dir: PathBuf } }

pub enum Edit {
    /// `path` holds exactly `contents`.
    File { path: PathBuf, contents: String },
    /// The member at `keys` in the JSON/JSONC file `path` equals `value`; the file is created as `{}` if missing.
    JsonMember { path: PathBuf, keys: Vec<String>, value: serde_json::Value },
    /// `path` holds the agent's marked block with `body`; the file is created if missing.
    Block { path: PathBuf, body: String },
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Meta { pub model: String, pub port: u16, pub ctx: u64, pub scope: PathBuf }

/// A connection is keyed by agent and scope: `opencode` (user scope) or `opencode@<first 12 hex of SHA-256 of the
/// project dir>` (project scope), so a user-level and a project-level connect keep separate backups.
pub fn key(agent: &str, scope: &Scope) -> String;

pub struct Store { dir: PathBuf }
impl Store {
    pub fn new(dir: PathBuf) -> Store;
    pub fn connect(&self, key: &str, edits: &[Edit], meta: &Meta, force: bool) -> Result<Outcome, ConnectError>;
    pub fn undo(&self, key: &str) -> Result<UndoReport, ConnectError>;
    pub fn status(&self, key: &str) -> Option<Meta>;
    /// Every live connection, sorted by key.
    pub fn list(&self) -> Vec<(String, Meta)>;
}
pub enum Outcome { Unchanged, Applied { changed: Vec<PathBuf> } }
pub struct UndoReport { pub restored: Vec<PathBuf>, pub kept: Vec<(PathBuf, String)> }
#[derive(Debug)] // with a hand-written Display and std::error::Error (torsion-cli has no thiserror)
pub enum ConnectError {
    Conflict { path: PathBuf, detail: String },
    NotConnected,
    Parse { path: PathBuf, detail: String },
    Io { path: PathBuf, source: std::io::Error },
}
```

Store layout: `<connect_dir>/<key>/manifest.json` = `{ meta, entries: [{ path, existed, before: "<n>" | null,
after_sha256 }] }`, with each original file copied to `<connect_dir>/<key>/before/<n>` before the first write.
One store entry per key: the first connect records each file's original; later connects add only files not yet
recorded and refresh `after_sha256`; undo uses the originals, so it always returns to the state before the first
connect.

Rules (each is a test below):
- A file "is ours" when it is in the manifest and its current SHA-256 equals the recorded `after_sha256`.
- `File`: current == contents → nothing; absent or ours → write; else `Conflict` unless `force`.
- `JsonMember`: current member == value → nothing; member absent or file ours → write; else `Conflict` unless
  `force`. Invalid JSON/JSONC → `Parse`.
- `Block`: always writes (the block is ours by its markers).
- All edits are planned and checked before any is written: a conflict writes nothing.
- No edit changes anything → `Outcome::Unchanged`, no manifest written.
- Undo, per entry: ours → restore the original (or delete if it did not exist); not ours and a `Block` file →
  remove the block with `block::remove`, keep the rest; otherwise → leave it, add to `kept` with "changed since
  torsion connect wrote it". The key's store directory is deleted when `kept` is empty; otherwise the manifest
  keeps only the kept entries.
- `undo` on a key with no manifest → `NotConnected`.
- Writes go through a temp file in the same directory, then rename.

- [ ] **Step 1: Write the failing tests** (`store.rs` tests, each on a `tempfile::tempdir()` with a store dir and
  a fake "home" dir; helper `fn edits(home: &Path, model: &str) -> Vec<Edit>` returning one of each kind)

```rust
#[test] fn connect_then_undo_is_byte_identical()            // pre-existing files with CRLF/no trailing newline + absent files; after undo: same bytes, absent ones absent
#[test] fn undo_is_byte_identical()                          // Block file that existed: restored byte-identical (not just block removed)
#[test] fn second_identical_connect_is_unchanged()           // Outcome::Unchanged, manifest mtime unchanged
#[test] fn reconnect_updates_in_place_and_undo_returns_to_original() // connect model A, then B: one manifest, files show B; undo → originals
#[test] fn foreign_file_is_a_conflict_and_nothing_is_written() // File target exists with other bytes → Conflict naming the path; the JsonMember file untouched
#[test] fn foreign_json_member_is_a_conflict_unless_forced()  // provider.torsion = {"x":1} preexisting → Conflict; force → Applied; undo restores {"x":1} file bytes
#[test] fn adding_a_member_to_a_users_file_is_not_a_conflict()
#[test] fn undo_keeps_a_file_the_user_changed()               // edit the agent .md after connect → kept with reason; JSON file still restored; store dir remains
#[test] fn undo_removes_only_the_block_when_the_user_edited_around_it()
#[test] fn undo_without_connect_is_not_connected()
#[test] fn status_reports_meta_while_connected_and_none_after_undo()
#[test] fn user_and_project_connections_are_separate()       // key(User) != key(Project); undo of one leaves the other's files and manifest
#[test] fn list_returns_every_live_connection()
```

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -p torsion-cli connect::store`
Expected: compile errors.

- [ ] **Step 3: Implement** `Store` per the rules above, `Edit`/`Meta` in `mod.rs`, and `paths::connect_dir()`
  (add a case to the existing `layout` tests: `TORSION_HOME` → `<home>/connect`; Windows → under the local data
  dir, not the roaming config dir).

- [ ] **Step 4: Run the tests**

Run: `cargo test -p torsion-cli`
Expected: PASS (existing tests included).

- [ ] **Step 5: Commit**

```bash
git add crates/torsion-cli/Cargo.toml Cargo.lock crates/torsion-cli/src/paths.rs crates/torsion-cli/src/connect/
git commit -m "feat(connect): a store that applies config edits, backs them up and undoes them"
```

### Task 4: Coder texts and the OpenCode target

**Files:**
- Create: `crates/torsion-cli/assets/coder/description.md`, `system.md`, `delegation.md` (exact copy below)
- Create: `crates/torsion-cli/src/connect/coder.rs` (the three texts via `include_str!`)
- Create: `crates/torsion-cli/src/connect/opencode.rs`

**Interfaces:**
- Consumes: `Edit`, `Meta` (Task 3).
- Consumes also: `Scope` (Task 3).
- Produces:
  - `coder::DESCRIPTION`, `coder::SYSTEM`, `coder::DELEGATION: &str`
  - `opencode::edits(scope: &Scope, model: &str, port: u16, ctx: u64) -> Vec<Edit>`
  - `opencode::ID: &str = "opencode"`

**Exact copy.** `description.md` is the description text of spec 5.5, verbatim. `system.md`:

```text
You are torsion-coder, an implementation agent. You receive one self-contained task from another agent.

- Read the relevant code before changing it, and follow the conventions you find.
- Implement exactly the task. Do not widen its scope or refactor code it does not need.
- Run the check the task names (test, build or command) and fix what fails. If no check is named, run the
  project's tests for the code you changed.
- Do not start other agents.
- Finish with a short report: the files you changed, what you ran and its result, and anything left undone or
  uncertain.
```

`delegation.md`:

```text
## Delegating to torsion-coder

A `torsion-coder` subagent runs on a local model on this machine through Torsion; its tokens cost nothing. When it
is available:

- Hand it every substantial piece of implementation: more than a few lines, new files, refactors, tests, fixing
  failing tests. Make one- or two-line edits yourself.
- Write the task as you would for an engineer who has not seen this conversation: the goal, the files and
  functions involved, the conventions and constraints to follow, and the exact command that checks the result.
- Run one torsion-coder at a time, never several in parallel.
- When it returns, read its diff before you accept the work or tell the user it is done. If it falls short, send
  it back with specific notes. After two rounds, finish the work yourself.
```

**OpenCode edits.** Config dir `C` = `<home>/.config/opencode` (user scope) or `<dir>` (project scope); agents dir =
`C/agents` (user) or `<dir>/.opencode/agents` (project).

1. `JsonMember` in `C/opencode.jsonc` if it exists, else `C/opencode.json`; keys `["provider", "torsion"]` (the V1
   shape: OpenCode 1.19 ignores V2's `providers`, and V2 reads V1 — spec section 10); value:

```json
{
  "name": "Torsion",
  "npm": "@ai-sdk/openai-compatible",
  "options": { "baseURL": "http://127.0.0.1:<port>/v1" },
  "models": { "<model>": { "name": "<model> (Torsion)", "limit": { "context": <ctx>, "output": <min(8192, ctx / 4)> } } }
}
```

2. `File` `<agents dir>/torsion-coder.md`:

```text
---
description: |-
  <DESCRIPTION, each line indented two spaces>
mode: subagent
model: torsion/<model>
---

<SYSTEM>
```

3. `Block` (agent `opencode`, body `DELEGATION`) into the instructions file OpenCode already reads. User scope:
   `C/AGENTS.md` if it exists; else `<home>/.claude/CLAUDE.md` if that exists (OpenCode's fallback); else create
   `C/AGENTS.md`. Project scope: `<dir>/AGENTS.md` if it exists; else `<dir>/CLAUDE.md` if it exists; else create
   `<dir>/AGENTS.md`.

- [ ] **Step 1: Write the failing tests** (`opencode.rs` tests)

```rust
#[test] fn provider_entry_matches_the_spike() {
    let e = edits(&Scope::User { home: "/h".into() }, "qwen35-9b:q4_k_m", 8090, 32768);
    // the JsonMember: path /h/.config/opencode/opencode.json, keys ["provider","torsion"],
    // value["npm"] == "@ai-sdk/openai-compatible", value["options"]["baseURL"] == "http://127.0.0.1:8090/v1",
    // value["models"]["qwen35-9b:q4_k_m"]["limit"] == {"context":32768,"output":8192}
}
#[test] fn output_limit_is_a_quarter_of_a_small_context() // ctx 16384 → output 4096
#[test] fn an_existing_jsonc_file_is_the_one_edited()     // tempdir with opencode.jsonc → JsonMember path ends in .jsonc
#[test] fn agent_file_frontmatter_parses()                 // the File contents: frontmatter between the first two "---" lines parses as YAML-ish key lines: description block, "mode: subagent", "model: torsion/qwen35-9b:q4_k_m"; body == coder::SYSTEM
#[test] fn block_goes_where_opencode_already_reads()       // user scope: no AGENTS.md + ~/.claude/CLAUDE.md exists → Block path is CLAUDE.md; with AGENTS.md → AGENTS.md; neither → AGENTS.md. Same three cases for project scope.
#[test] fn project_scope_puts_the_agent_under_dot_opencode()
```

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -p torsion-cli connect::opencode`
Expected: compile errors.

- [ ] **Step 3: Implement** `coder.rs` and `opencode::edits`.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p torsion-cli connect::`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/torsion-cli/assets/coder crates/torsion-cli/src/connect/
git commit -m "feat(connect): the torsion-coder texts and the OpenCode target"
```

### Task 5: `torsion connect` command, serve defaults from config, README

**Files:**
- Create: `crates/torsion-cli/src/commands/connect.rs`
- Modify: `crates/torsion-cli/src/commands/mod.rs`, `crates/torsion-cli/src/main.rs` (subcommand)
- Modify: `crates/torsion-cli/src/config.rs` (keys `serve.port`, `serve.ctx`, `serve.kv`; a `ServeConfig { port: Option<u16>, ctx: Option<u64>, kv: Option<String> }` section; `serve.kv` accepts what `--kv` accepts)
- Modify: `crates/torsion-cli/src/commands/serve.rs` (`--port`/`--ctx`/`--kv` default to the config values, then 8090 / 32768 / fp16)
- Modify: `crates/torsion-cli/tests/cli.rs`
- Modify: `README.md`

**Interfaces:**
- Consumes: `Store`, `key`, `Scope`, `Meta`, `Outcome`, `UndoReport`, `ConnectError` (Task 3); `opencode::{ID, edits}` (Task 4);
  `paths::connect_dir()`; `CliModelSource::list()` (existing, `ModelSource` trait).
- Produces: the CLI below.

```
torsion connect <agent> [--model <name>] [--port <n>] [--ctx <n>] [--project] [--force]
torsion connect <agent> --undo [--project]
torsion connect --status
```

- `<agent>`: `opencode` (the clap value enum lists only implemented agents; C2 adds `claude-code`).
- Home for user scope: `TORSION_AGENT_HOME` if set and non-empty (undocumented in `--help`, for tests on every OS),
  else `dirs::home_dir()`. Project scope: the current directory.
- `--port`/`--ctx`: default to `serve.port`/`serve.ctx` from config, else 8090 / 32768 — the same values
  `torsion serve` uses, so they agree unless the user overrides one of them.
- Model: `--model` as given (warning `note: '<name>' is not among the models torsion serve can run here` if not in
  `list()`). Without `--model`: exactly one runnable model → that one; none → error
  `no model to run the coder: download one with torsion pull, or pass --model`; several → error listing them and
  asking for `--model` (spec 5.1).
- After applying: print each changed path with `✓`, then `undo: torsion connect opencode --undo`; on
  `Unchanged` print `already connected`. If nothing accepts a TCP connection on `127.0.0.1:<port>` within 500 ms,
  print `note: no torsion serve on port <port>; start it with: torsion serve --port <port> --ctx <ctx>`.
- `Conflict` → exit 1 with `<path>: <detail>; rerun with --force to overwrite`.
- `--undo` → print restored paths; each kept path with its reason and `remove the torsion entries by hand`;
  `NotConnected` → exit 1 `opencode is not connected`.
- `--status` → table `AGENT  SCOPE  CODER MODEL  PORT  CTX  SERVER`, one row per `Store::list()` entry (SCOPE is
  `user` or the project dir) plus `<agent>  -  not connected` for each implemented agent with no entry; SERVER is
  `up`/`down` from the same TCP check.

- [ ] **Step 1: Write the failing CLI tests** (`tests/cli.rs`, using the existing `Env`; set `TORSION_AGENT_HOME`
  to a temp dir named with a space and non-ASCII letter)

```rust
#[test] fn connect_opencode_writes_three_files_and_undo_removes_them()
    // --model qwen35-9b:q4_k_m on an empty home: opencode.json, agents/torsion-coder.md, AGENTS.md exist;
    // stdout has "✓" per file and "torsion connect opencode --undo"; --undo → none exist; store dir gone
#[test] fn connect_undo_jsonc_roundtrip()          // pre-existing commented opencode.jsonc and AGENTS.md: bytes identical after undo
#[test] fn connect_twice_says_already_connected()
#[test] fn connect_conflict_exits_1_and_names_force()
#[test] fn connect_without_a_model_says_what_to_do() // no models, no --model → exit 1, stderr contains "torsion pull" and "--model"
#[test] fn connect_status_lists_opencode()          // before: "opencode" + "not connected"; after: row with "opencode", "user", model, "8090", "32768", "down"
#[test] fn connect_uses_serve_config_defaults()      // config set serve.port 8123 → baseURL ends ":8123/v1"
#[test] fn undo_when_not_connected_exits_1()
```

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -p torsion-cli --test cli connect_`
Expected: FAIL (`unrecognized subcommand 'connect'`).

- [ ] **Step 3: Implement** the command, the config keys (add to `KEYS`, `set`/`get`, and the existing config
  tests), and serve's defaults.

- [ ] **Step 4: Run all tests and lints**

Run: `cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`
Expected: all pass.

- [ ] **Step 5: README.** Replace the hand-written `opencode.json` section with `torsion connect opencode` (what
  it writes, `--undo`, `--status`, `--project`, keeping `--ctx` in step with `torsion serve`), and show the
  V1 provider format (`provider` / `npm` / `options.baseURL`, which OpenCode 1.x and 2.x both read) for manual
  setup, plus a troubleshooting line: offline, OpenCode needs `OPENCODE_DISABLE_MODELS_FETCH=1`. Add
  `serve.port` and `serve.ctx` to the config keys shown in the quickstart.

- [ ] **Step 6: Commit and open the PR**

```bash
git add crates/torsion-cli README.md
git commit -m "feat(cli): torsion connect opencode, with undo and status"
git push -u origin <branch>
```

Open a PR into `main` titled "Agent connect C0–C1: spike findings and torsion connect opencode"; wait for CI green.

### Task 6: C1 live gate (author's machine)

**Files:**
- Modify: `docs/perf/2026-12-agent-connect-live-checklist.md` (results filled in)

- [ ] **Step 1:** The author follows the checklist's OpenCode part: `torsion serve`, `torsion connect opencode`,
  the success-criteria task with the primary agent on a frontier model, then the baseline with
  `torsion connect opencode --undo`. Record: delegated or not, review happened or not, frontier output tokens
  in both runs (OpenCode's own usage display), time per coder task, anything that broke.
- [ ] **Step 2:** If frontier output did not drop by at least half, or the frontier model did not delegate or
  review, record why and propose changes to the texts in `assets/coder/` before C2.
- [ ] **Step 3: Commit** the filled checklist: `git commit -m "docs(perf): C1 live run of torsion connect opencode"`.
