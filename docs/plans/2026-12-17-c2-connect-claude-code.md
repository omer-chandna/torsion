# Agent connect C2 (Claude Code) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `torsion connect claude-code`. Claude Code keeps its main conversation on the user's Anthropic login,
and Torsion serves the `torsion-coder` subagent's requests from a local model and forwards everything else to
Anthropic unchanged.

**Architecture:**
- **Engine output.** The engine thread stops formatting OpenAI chunks and sends format-neutral messages (started,
  text delta, done, fail, count). Each front door renders them in its own wire format.
- **Front door.** A new `anthropic.rs` in `torsion-server` translates Anthropic Messages requests into the existing
  internal `ChatRequest` and renders the neutral messages as Messages JSON or SSE.
- **Forwarding.** A new `proxy.rs` forwards every request whose `model` is not local, and every path Torsion does
  not serve, to Anthropic byte for byte. It does this only while `claude-code` is connected and only on a loopback
  bind.
- **CLI.** `torsion-cli` gains the `claude-code` connect target, the feature-loss prompt, two `connect.*` config keys,
  and the wiring that tells `torsion serve` to forward.

**Tech Stack:** Rust 2024, axum 0.8, tokio, reqwest 0.12 (`default-features = false`, features `rustls-tls`,
`stream`: no decompression, so bytes pass unchanged), serde_json. Tests use the CPU toy engine (`tests/common`),
`tiny_http` 0.12 as the fake upstream, `tempfile` and `assert_cmd`.

**Spec:** `docs/specs/2026-12-16-agent-connect-design.md`. This is phase C2 of §7, with §5.2–5.6, §5.8–5.9 and the
Claude Code findings in §10. It builds on C1 (PR #4, merged), whose plan is
`docs/plans/2026-12-16-c0-c1-connect-opencode.md`. C3 (usage accounting) is not part of this plan.

## Global Constraints

- Feature branch, one concern per commit, PR into `main`, and CI green on ubuntu, windows and macos:
  `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`.
- Commits carry no AI co-author trailers.
- Anti-goals (spec §2):
  - Never alter, buffer or delay forwarded traffic. Forward headers (except hop-by-hop and `Host`), body bytes,
    status and error bodies unchanged.
  - Never allowlist `anthropic-beta` values.
  - Never log, print or store headers, prompts or completions of forwarded traffic. `proxy.rs` has no
    `eprintln!`/`println!`.
- Forwarding happens only when (a) `torsion serve` was given an upstream (the CLI does this only while a
  `claude-code` connection exists, per the spec §3 amendment) and (b) the server is bound to a loopback address.
  Otherwise a non-local model gets an Anthropic-format error, never a forward.
- A frontier request never waits for the engine thread. The route decision uses the cached model list and never
  triggers a disk rescan.
- The 2 MiB body limit applies to requests served locally. Forwarded bodies pass at any size.
- Chat Completions behaviour is unchanged: every existing test in `crates/torsion-server/tests/api.rs` passes
  unmodified after each task.
- Connect inherits every C1 rule: conflicts are refused unless `--force`; undo is byte-identical; symlinks and
  file modes are kept; paths may contain spaces and non-ASCII letters.

## Review Focus

1. **Subscription login headers.** `Authorization: Bearer …`, two separate `anthropic-beta` header lines, and a
   query string (`?beta=true`) must reach the upstream exactly as sent: every value, in order. Owned by Task 4:
   `forwarded_request_is_byte_identical`.
2. **`torsion serve` started before `torsion connect claude-code`.** Its upstream is off, so the main
   conversation's first request must get a clear Anthropic-format error saying to restart `torsion serve`, not a
   generic 404 or a silent local attempt. Owned by Task 4: `a_claude_model_without_an_upstream_says_to_restart`.
3. **The client leaves mid-stream** (Esc in Claude Code). The upstream connection must be dropped, not read to the
   end. Owned by Task 4: `client_disconnect_drops_the_upstream`.
4. **Real Claude Code coder transcripts.** These carry `thinking` blocks, `tool_result` content given as a string
   or as blocks (including an image and `is_error`), `cache_control`, and a `system` given as blocks. They must
   translate without a 400. Owned by Task 2: `claude_code_transcript_translates`.
5. **A `~/.claude/settings.json` the user already owns,** with other `env` keys, `permissions` and hooks. Connect
   must add only its two `env` members, and undo must restore the file byte-identically. A pre-set
   `ANTHROPIC_BASE_URL` to a corporate gateway is a conflict that names `connect.anthropic_upstream`. Owned by
   Task 5: `connect_claude_code_keeps_existing_settings` and `connect_claude_code_refuses_a_foreign_base_url`.

---

### Task 1: Format-neutral engine output

A refactor with no change in behaviour, so that a second front door can render the engine's output.

**Files:**
- Modify: `crates/torsion-server/src/model.rs` (`Msg`, `Out`, `Worker::chat`)
- Modify: `crates/torsion-server/src/openai.rs` (OpenAI rendering of `Msg`)
- Modify: `crates/torsion-server/src/app.rs` (`chat` handler)
- Modify: `crates/torsion-server/src/parse.rs` (`Delta` becomes `pub(crate)` if it is not already)

**Interfaces:**
- Produces, in `model.rs`:

```rust
pub(crate) enum Msg {
    /// Every check passed and generation is starting; a stream may begin.
    Started { id: String, created: u64, model: String, prompt_tokens: usize },
    /// Text as it is decoded (content and reasoning; either may be empty).
    Delta(Delta),
    /// The request finished: content, tool calls, finish reason and usage.
    Done(Box<Completion>),
    /// The request failed; before `Started` the HTTP side answers with the error's status.
    Fail(ApiError),
    /// `count_only` requests: the rendered prompt's token count (Task 2 sends it).
    Count(usize),
}
```

- `Completion` gains `pub stop_sequence: Option<String>`: the stop string that ended generation, if one did.
- `openai.rs` gains `pub(crate) fn openai_events(rx: UnboundedReceiver<Msg>, first: Msg, include_usage: bool) ->
  impl Stream<Item = String>`. It yields exactly the `data:` payloads the engine sends today, in the same order:
  the role chunk on `Started`, a chunk per non-empty `Delta`, then on `Done` the tool-call chunks, the finish
  chunk, the usage chunk (if `include_usage`) and `[DONE]`. A `Fail` after `Started` yields the error body and
  `[DONE]`.
- The engine thread never builds JSON for the wire again. `chunk`, `usage_chunk` and `tool_call_json` are called
  only from `openai.rs` and `app.rs`.

- [ ] **Step 1: Pin the stream order with a test before refactoring.** Add `stream_with_tool_call_keeps_chunk_order`
  to `tests/api.rs`. Reuse `prompt_giving_tool_call` and request `stream: true` with
  `stream_options.include_usage`. Assert the sequence of chunk kinds: `role`, any `content`, `tool_calls` (index 0),
  `finish_reason: "tool_calls"`, `usage`, `[DONE]`.
- [ ] **Step 2: Run it.** `cargo test -p torsion-server --test api stream_with_tool_call_keeps_chunk_order`.
  Expected: PASS. It pins today's behaviour.
- [ ] **Step 3: Implement.** Do the `Msg` refactor, `openai_events`, and `stop_sequence` (set where the stop scan
  finds `hit`).
- [ ] **Step 4: Verify.** `cargo test -p torsion-server`. Expected: every test passes, with `tests/api.rs`
  unmodified apart from Step 1's test.
- [ ] **Step 5: Commit.** `refactor(server): the engine thread sends format-neutral output`

### Task 2: Anthropic Messages front door, non-streaming

**Files:**
- Create: `crates/torsion-server/src/anthropic.rs`
- Modify: `crates/torsion-server/src/openai.rs` (`ChatRequest` internal fields)
- Modify: `crates/torsion-server/src/model.rs` (output clamp, count-only)
- Modify: `crates/torsion-server/src/app.rs` (routes), `crates/torsion-server/src/lib.rs` (docs)
- Create: `crates/torsion-server/tests/anthropic.rs` (unit fixtures go in `anthropic.rs`'s own `mod tests`)

**Interfaces:**
- Consumes: Task 1's `Msg`, `Completion.stop_sequence`.
- Produces:
  - `ChatRequest` gains `#[serde(skip)] pub output_floor: Option<usize>` and `#[serde(skip)] pub count_only: bool`.
  - `anthropic::to_chat(body: &Value) -> Result<ChatRequest, AnthropicError>`: the translation of spec §5.4.
  - `anthropic::message_json(c: &Completion) -> Value`: the non-streaming response.
  - `pub(crate) struct AnthropicError { status: StatusCode, kind: &'static str, message: String }`, with
    `IntoResponse` producing `{"type":"error","error":{"type":kind,"message":message}}`, and
    `From<ApiError> for AnthropicError`. The status/type mapping:
    - 400 and 415 → `invalid_request_error`
    - 403 → `permission_error`
    - 404 → `not_found_error`
    - 413 → `request_too_large`
    - 503 (shutting down) → status 529 with `overloaded_error`
    - anything else → 500 with `api_error`
  - Routes: `POST /v1/messages` and `POST /v1/messages/count_tokens` (also without the `/v1` prefix). In this task
    both are served locally; an unknown model is a 404 `not_found_error`. Task 4 adds routing.
- Decisions made here:
  - **Tool-call ids:** `toolu_` plus the 24 hex digits of the parser's `call_…` id. Incoming `tool_use` ids pass
    into the template unchanged.
  - **Message id:** `msg_` plus 24 hex digits, built the way `new_id` builds its digits.
  - **Clamp (engine, when `output_floor` is `Some(f)`):** if `prompt + f > ctx`, fail with
    `ApiError::context_length` and message exactly `prompt is too long: {prompt} tokens > {ctx - f} maximum`.
    Otherwise `max_new = min(requested, ctx - prompt)`. The front door sets `f = 1024`. Chat Completions leaves it
    `None`, so its rule is unchanged.
  - **`count_only`:** the engine renders and encodes, sends `Msg::Count(prompt)` and returns before loading any
    engine. It is queued like any job; Claude Code does not call `count_tokens` (spec §10 e), so waiting behind a
    generation is acceptable.
  - **Reasoning is dropped** from Anthropic responses (spec §5.4 default).
  - **`stop_reason`:** `tool_calls` → `tool_use`; `length` → `max_tokens`; `stop` with `stop_sequence` →
    `stop_sequence`; `stop` → `end_turn`.
  - **Usage:** `{input_tokens: prompt_tokens - cached_tokens, output_tokens, cache_read_input_tokens:
    cached_tokens, cache_creation_input_tokens: 0}`. This follows Anthropic's convention, where `input_tokens`
    excludes cache reads.

- [ ] **Step 1: Write the failing translation tests** in `anthropic.rs` `mod tests`:

```rust
#[test] fn system_string_and_blocks_become_one_system_message()
#[test] fn tool_use_and_tool_result_map_to_tool_calls_and_tool_messages()
    // assistant [text "ok", tool_use{id:"toolu_1",name:"Read",input:{"file_path":"a"}}]
    //   → {"role":"assistant","content":"ok","tool_calls":[{"id":"toolu_1","type":"function",
    //      "function":{"name":"Read","arguments":{"file_path":"a"}}}]}
    // user [tool_result{tool_use_id:"toolu_1",content:[text "x", image]}, text "next"]
    //   → {"role":"tool","tool_call_id":"toolu_1","content":"x\n[image omitted]"}, {"role":"user","content":"next"}
#[test] fn thinking_blocks_are_dropped_and_images_omitted()
#[test] fn tools_become_functions_and_server_tools_are_dropped()
    // {name,description,input_schema} → {"type":"function","function":{name,description,"parameters":input_schema}};
    // {"type":"web_search_20250305","name":"web_search"} (no input_schema) → dropped; tool_choice {type:"none"} → no tools
#[test] fn max_tokens_stop_sequences_and_ignored_fields()
    // max_tokens 32000 → max_tokens Some(32000), output_floor Some(1024); stop_sequences → stop;
    // thinking, metadata, output_config, context_management, temperature accepted
#[test] fn claude_code_transcript_translates()      // Review Focus 4: fixture tests/fixtures/claude_code_coder.json
#[test] fn errors_map_to_anthropic_types()          // the status/type table above
#[test] fn message_json_shapes_text_tool_use_and_stop_reasons()
```

  The fixture `crates/torsion-server/tests/fixtures/claude_code_coder.json` is a coder request in the shape
  spec §10 records: `system` as blocks with `cache_control`, roughly 5 tools, `thinking`, `metadata`,
  `output_config`, `context_management`, and an assistant turn with `thinking` + `text` + `tool_use`. It is
  followed by a user turn whose `tool_result` has string content, a second with block content including an image,
  and a third with `is_error: true`. Write it by hand; it is not a recording.

- [ ] **Step 2: Write the failing API tests** in `tests/anthropic.rs`, over the toy engine:

```rust
#[tokio::test] async fn messages_non_stream_returns_a_message()
    // type "message", role "assistant", id starts "msg_", content[0].type "text", stop_reason end_turn|max_tokens,
    // usage.input_tokens + usage.cache_read_input_tokens == prompt tokens of the same chat via /v1/chat/completions
#[tokio::test] async fn messages_tool_use_round_trip()    // same trick as api.rs prompt_giving_tool_call; stop_reason "tool_use", id starts "toolu_"
#[tokio::test] async fn max_tokens_above_the_context_is_clamped()  // ctx 8192, max_tokens 32000 → 200
#[tokio::test] async fn too_long_prompt_uses_claude_codes_wording()
    // ctx 2048, a prompt of ~1500 tokens → 400, error.type invalid_request_error,
    // message matches ^prompt is too long: \d+ tokens > 1024 maximum$
#[tokio::test] async fn count_tokens_matches_the_prompt()  // == usage.input_tokens + cache_read of a fresh message
#[tokio::test] async fn unknown_model_is_an_anthropic_404()
```

- [ ] **Step 3: Run.** `cargo test -p torsion-server anthropic`. Expected: FAIL (`anthropic` module missing).
- [ ] **Step 4: Implement** `to_chat`, `message_json`, `AnthropicError`, the clamp, `count_only` and the two
  routes. Non-streaming `messages` waits for `Msg::Done`, as `chat` does.
- [ ] **Step 5: Verify.** `cargo test -p torsion-server`. Expected: all pass.
- [ ] **Step 6: Commit.** `feat(server): Anthropic Messages front door for local models`

### Task 3: Streaming Messages

**Files:**
- Modify: `crates/torsion-server/src/anthropic.rs`, `crates/torsion-server/src/app.rs`
- Modify: `crates/torsion-server/tests/anthropic.rs`

**Interfaces:**
- Consumes: Task 1's `Msg`; Task 2's `message_json` decisions (ids, `stop_reason`, usage).
- Produces: `pub(crate) struct SseState` with `fn on(&mut self, m: Msg) -> Vec<(&'static str, Value)>` (event
  name, data). It is a pure state machine, unit-tested without a server. The handler wraps the receiver: when no
  `Msg` arrives for `ping_every` it emits `("ping", {"type":"ping"})`.
- `ServerConfig` gains `#[doc(hidden)] pub ping_every: Duration` (default 10 s), so a test can lower it.
- Event sequence:
  - `Started` → `message_start`, carrying `{message: {id, type:"message", role:"assistant", model, content: [],
    stop_reason: null, stop_sequence: null, usage: {input_tokens: prompt_tokens, output_tokens: 0}}}`.
  - First non-empty content `Delta` → `content_block_start` (index 0, `{type:"text", text:""}`). Each content delta
    → `content_block_delta` with `text_delta`. Reasoning deltas are dropped.
  - `Done`:
    - closes the open text block with `content_block_stop`;
    - for each tool call, at the next index: `content_block_start` (`{type:"tool_use", id, name, input:{}}`), one
      `content_block_delta` (`{type:"input_json_delta", partial_json: <whole arguments JSON>}`) and
      `content_block_stop`;
    - then `message_delta` (`{delta: {stop_reason, stop_sequence}, usage: {output_tokens, input_tokens,
      cache_read_input_tokens, cache_creation_input_tokens: 0}}`) and `message_stop`.
  - `Fail` after `Started` → `error` (`{type:"error", error:{type, message}}`), and the stream ends.
- SSE lines are `event: <name>` plus `data: <json>`.

- [ ] **Step 1: Write the failing tests.**

```rust
// anthropic.rs mod tests
#[test] fn sse_text_only_sequence()      // Started, Delta("he"), Delta("llo"), Done(stop) → exact event list
#[test] fn sse_tool_use_after_text()     // text block index 0, tool_use index 1, stop_reason tool_use
#[test] fn sse_reasoning_only_opens_no_block()
#[test] fn sse_fail_after_start_is_an_error_event()
// tests/anthropic.rs
#[tokio::test] async fn messages_stream_matches_non_stream()
    // concatenated text_delta == non-stream content[0].text; event names in order
#[tokio::test] async fn a_ping_arrives_while_the_engine_is_busy()
    // config with ping_every = 200 ms; a hook holds the first request (as api.rs concurrent_requests_serialize
    // does); a second, queued streaming request receives `event: ping` before its message_start
```

- [ ] **Step 2: Run.** `cargo test -p torsion-server sse` and `… --test anthropic stream`. Expected: FAIL.
- [ ] **Step 3: Implement** `SseState`, the ping wrapper and `ServerConfig::ping_every`.
- [ ] **Step 4: Verify.** `cargo test -p torsion-server`. Expected: all pass.
- [ ] **Step 5: Commit.** `feat(server): streaming Anthropic Messages`

### Task 4: Routing and pass-through

**Files:**
- Create: `crates/torsion-server/src/proxy.rs`
- Modify:
  - `crates/torsion-server/Cargo.toml`: add `reqwest = { version = "0.12", default-features = false, features =
    ["rustls-tls", "stream"] }` and `http = "1"` if needed; dev-dependency `tiny_http = "0.12"`.
  - `crates/torsion-server/src/model.rs`: `ServerConfig.upstream`, `Route` and `ModelSource::route`.
  - `crates/torsion-server/src/app.rs`: messages routing, fallback, `/v1/models`, body limits.
  - `crates/torsion-server/src/lib.rs`: exports and docs.
  - `crates/torsion-cli/src/model_source.rs`: a `route` override.
- Create: `crates/torsion-server/tests/proxy.rs`

**Interfaces:**
- Produces:
  - `ServerConfig.upstream: Option<String>`. This is a base URL such as `https://api.anthropic.com`, with no
    trailing slash; `None` turns forwarding off. It defaults to `None`.
  - `pub enum Route { Local, Upstream }` and, on `ModelSource`, `fn route(&self, name: &str) -> Route`. Its default
    implementation returns `Local` iff `self.list()` contains `name`. `CliModelSource` overrides it: `Local` iff
    `matches(&self.cached(), name)` is non-empty or `local_gguf_path(name, cfg!(windows))` is `Some`. It never
    calls `rescan`.
  - `proxy::Upstream::new(base: &str) -> Result<Upstream, ServeError>`. It wraps a `reqwest::Client` built with
    `redirect::Policy::none()` and `connect_timeout(30 s)`, and no total timeout.
    `async fn forward(&self, method, path_and_query, headers, body: Bytes) -> Response`.
- Messages handler flow:
  - The body is read with no size limit (`DefaultBodyLimit::disable()` on these routes only).
  - Only `model` is parsed (`struct Pick { model: Option<String> }`). A missing `model` is `Local`. Invalid JSON is
    a 400 `invalid_request_error`.
  - `route` runs inside `spawn_blocking`. Then:
    - `Local` and body over 2 MiB → 413 `request_too_large`.
    - `Local` → Tasks 2–3.
    - `Upstream` with `upstream` set and a loopback bind → `forward`.
    - `Upstream` with `upstream` set but a non-loopback bind → 403 `permission_error`: "forwarding to Anthropic is
      off because torsion serve is not on a loopback address".
    - `Upstream` with no upstream → 404 `not_found_error`: "`{model}` is not a model torsion serve runs, and
      forwarding to Anthropic is off: run `torsion connect claude-code`, then restart `torsion serve`".
- Fallback: with an upstream and a loopback bind, any other path or method is forwarded (for example
  `HEAD /api/hello`). Otherwise it is today's 404. Chat Completions stays local-only.
- `GET /v1/models` with an upstream and an `anthropic-version` request header returns the Anthropic list shape:
  local models first (`{type:"model", id, display_name: id, created_at: "1970-01-01T00:00:00Z"}`), then the
  upstream's `data` entries (fetched with the same request headers). If the upstream fails, it returns the local
  list only. Without that header, it returns today's OpenAI list.
- Header rules, both directions:
  - Drop `connection`, `keep-alive`, `proxy-authenticate`, `proxy-authorization`, `te`, `trailer`,
    `transfer-encoding` and `upgrade`, plus any header named in `Connection`.
  - On the request, also drop `host` and `content-length`.
  - Keep every other header line, including repeats and their order.
  - The response body is `Body::from_stream(resp.bytes_stream())`.
- An upstream connection or TLS error → 502 `api_error` with the header `x-should-retry: true`. The message names
  the upstream host, not the request.

- [ ] **Step 1: Write the failing tests** in `tests/proxy.rs`. The fake upstream is `tiny_http` on 127.0.0.1:0, on
  a thread. It records method, URL, raw header lines and body, and answers from a script:

```rust
#[tokio::test] async fn forwarded_request_is_byte_identical()
    // Review Focus 1: POST /v1/messages?beta=true, model "claude-opus-5-5", Authorization: Bearer t,
    // two anthropic-beta lines, x-api-key, a 3 MiB body → upstream saw the same path+query, both beta lines in
    // order, the same auth headers, the body byte-identical; the client got upstream's status, headers, body
#[tokio::test] async fn a_slow_stream_arrives_chunk_by_chunk()
    // upstream writes "event: ping\n\n", then waits on a channel the test releases only after the client
    // has read that first chunk (common::Resp::next_chunk)
#[tokio::test] async fn upstream_errors_pass_unchanged()       // 429 + retry-after + JSON body, byte-identical
#[tokio::test] async fn unreachable_upstream_is_a_502_to_retry() // upstream "http://127.0.0.1:1"
#[tokio::test] async fn forwarding_does_not_wait_for_the_engine()
    // a hook blocks the engine on Event::Started of a local request; a forwarded request completes meanwhile
#[tokio::test] async fn a_non_loopback_bind_refuses_to_forward()  // host "0.0.0.0" → 403 permission_error
#[tokio::test] async fn a_claude_model_without_an_upstream_says_to_restart()  // Review Focus 2
#[tokio::test] async fn other_paths_are_forwarded_and_chat_stays_local()
    // HEAD /api/hello reaches upstream; /v1/chat/completions with model "claude-x" is today's 404, not forwarded
#[tokio::test] async fn models_merge_local_first()                // with and without anthropic-version
#[tokio::test] async fn client_disconnect_drops_the_upstream()     // Review Focus 3: the fake sees its write fail
#[tokio::test] async fn a_large_local_request_is_413()             // toy-a with a 3 MiB body → request_too_large
```

  In `crates/torsion-cli/src/model_source.rs` `mod tests`: `route_uses_the_cached_list_and_never_rescans`. It
  counts `scan` calls: `route("claude-opus-5-5")` is `Upstream`, a cached name is `Local`, and the count is
  unchanged.

- [ ] **Step 2: Run.** `cargo test -p torsion-server --test proxy` and `cargo test -p torsion-cli route_`.
  Expected: FAIL.
- [ ] **Step 3: Implement** `proxy.rs`, `Route`, `ServerConfig.upstream`, and the handler and fallback changes. The
  startup line in `serve_until` adds `, forwarding other models to <upstream>` when an upstream is set.
- [ ] **Step 4: Verify.** `cargo test --workspace`. Expected: all pass.
- [ ] **Step 5: Commit.** `feat(server): forward Claude Code's own traffic to Anthropic unchanged`

### Task 5: `torsion connect claude-code`, the feature-loss prompt, and serve wiring

**Files:**
- Create: `crates/torsion-cli/src/connect/claude_code.rs`
- Modify:
  - `crates/torsion-cli/src/connect/mod.rs` (the `Scope::User.claude` field)
  - `crates/torsion-cli/src/commands/connect.rs` (agent `claude-code`, `--yes`, the prompt, output)
  - `crates/torsion-cli/src/config.rs` (keys `connect.accept_feature_loss`, `connect.anthropic_upstream`)
  - `crates/torsion-cli/src/commands/serve.rs` (upstream decision)
  - `crates/torsion-cli/tests/cli.rs`
  - `README.md`
  - `docs/specs/2026-12-16-agent-connect-design.md` (§5.9 table, §10 note on the too-long `M`)
  - `docs/perf/2026-12-agent-connect-live-checklist.md` (the C2 part: restart serve after connect)

**Interfaces:**
- Consumes: C1's `Store`, `Edit`, `Scope`, `key`, `block` and `coder::{DESCRIPTION, SYSTEM, DELEGATION}`; Task 4's
  `ServerConfig.upstream`.
- Produces:
  - `Scope::User { home, config, claude }`. `claude` is `$CLAUDE_CONFIG_DIR` when set and absolute, else
    `home/.claude`, and the command resolves it as it does `XDG_CONFIG_HOME`. `Scope::user(home)` (test-only) sets
    `home/.claude`.
  - `claude_code::ID = "claude-code"`.
  - `claude_code::edits(scope: &Scope, model: &str, port: u16, ctx: u64) -> Vec<Edit>`:
    - `JsonMember` `["env","ANTHROPIC_BASE_URL"]` = `"http://127.0.0.1:{port}"` and
      `["env","CLAUDE_CODE_MAX_CONTEXT_TOKENS"]` = `"{ctx}"` (both strings). They go in `claude/settings.json`
      (user) or `dir/.claude/settings.local.json` (project: the file Claude Code reads and that is not committed).
    - `File` `agents/torsion-coder.md`, under `claude/` or `dir/.claude/`, holding:
      `---\nname: torsion-coder\ndescription: <JSON string of DESCRIPTION.trim_end()>\nmodel: <JSON string of
      model>\ndisallowedTools: Agent\n---\n\n<SYSTEM>`.
    - `Block` `DELEGATION` → `claude/CLAUDE.md` (user) or `dir/CLAUDE.md` (project). A block another agent wrote in
      the same file (OpenCode falls back to `~/.claude/CLAUDE.md`) is left as it is: each agent's block is
      separate, so undoing one never removes the other's protocol.
  - `claude_code::LOST: &[Lost]`, with `pub struct Lost { feature: &'static str, loss: &'static str, checked:
    &'static str }`. One entry: `settings sync` / "your Claude Code settings do not sync to your other devices
    while connected" / `"2.1.350"` (spec §10 f).
  - `pub enum Answer { Yes, No, Always }` and `claude_code::ask(lost: &[Lost], input: &mut dyn BufRead, out: &mut
    dyn Write) -> io::Result<Answer>`. It prints spec §5.9's block verbatim. `y`/`yes` → Yes; `a`/`always` →
    Always; anything else, including empty input or EOF → No.
  - Config: `connect.accept_feature_loss` (`true`/`false`) and `connect.anthropic_upstream` (an `http://` or
    `https://` URL with no path, the trailing `/` trimmed). Section: `ConnectConfig { accept_feature_loss:
    Option<bool>, anthropic_upstream: Option<String> }`.
  - `commands::serve::upstream_for(cfg: &Config, connections: &[(String, Meta)]) -> Option<String>`. It returns
    `Some(cfg.connect.anthropic_upstream or "https://api.anthropic.com")` iff a connection's agent is
    `claude-code`.
- Command behaviour for `claude-code` (connect, not undo), after the model is chosen and before any write:
  - Print the `LOST` block.
  - If `connect.accept_feature_loss` is true, print only the list and continue.
  - Else, with `--yes`, continue.
  - Else, when stdin is a terminal, `ask`: `Always` → set and save `connect.accept_feature_loss = true`, then
    continue; `No` → stop with "stopped; nothing was changed".
  - Else stop: "Claude Code loses the features above behind a gateway; rerun with --yes to accept".
- After `Applied`:
  - print `Claude models pass through to Anthropic unchanged. Keep torsion serve running while you use Claude
    Code.`;
  - if a server answers on the port, also print `restart torsion serve so it starts forwarding`.
- A conflict on `ANTHROPIC_BASE_URL` adds: `to keep that gateway, set it as Torsion's upstream: torsion config set
  connect.anthropic_upstream <url>`.
- `torsion serve` passes `upstream_for(...)`. When it is `Some` and `--host` is not loopback, it prints a warning
  that forwarding is off.

- [ ] **Step 1: Write the failing tests.**

```rust
// connect/claude_code.rs mod tests
#[test] fn user_scope_files()        // settings.json, agents/torsion-coder.md, CLAUDE.md under claude dir; values as above
#[test] fn project_scope_uses_settings_local()
#[test] fn agent_file_frontmatter()  // name, quoted description == DESCRIPTION.trim_end(), quoted model, disallowedTools: Agent
#[test] fn ask_reads_yes_no_always_and_defaults_to_no()  // "y\n" "yes\n" "a\n" "\n" "" "maybe\n"
// commands/serve.rs mod tests
#[test] fn upstream_only_while_claude_code_is_connected()  // none / opencode only / claude-code / custom upstream
// config.rs: connect keys set/get, bad URL and bad bool refused
// tests/cli.rs (connect helper also env_remove("CLAUDE_CONFIG_DIR"))
#[test] fn connect_claude_code_writes_three_files_and_undo_restores()
#[test] fn connect_claude_code_keeps_existing_settings()   // Review Focus 5: pre-existing env/permissions/hooks, byte-identical undo
#[test] fn connect_claude_code_refuses_a_foreign_base_url() // exit 1, stderr names --force and connect.anthropic_upstream
#[test] fn connect_claude_code_without_a_terminal_needs_yes() // no --yes: exit 1, names --yes, nothing written
#[test] fn accept_feature_loss_skips_the_question()
#[test] fn connect_claude_code_follows_claude_config_dir()
#[test] fn status_lists_both_agents()
```

- [ ] **Step 2: Run.** `cargo test -p torsion-cli claude` and `cargo test -p torsion-cli --test cli claude`.
  Expected: FAIL.
- [ ] **Step 3: Implement** everything in Interfaces.
- [ ] **Step 4: README.** Add a "Connect Claude Code" section beside OpenCode's, covering:
  - what it writes;
  - that Claude models are forwarded to Anthropic unchanged, and only while connected;
  - that `torsion serve` must be running and restarted after connect;
  - `connect.anthropic_upstream` for corporate gateways;
  - the feature list and `--yes`;
  - undo.
- [ ] **Step 5: Spec and checklist.**
  - Spec §5.9 gets the `LOST` table with its checked version.
  - Spec §5.4 records that `M` in the too-long message is `ctx − 1024`.
  - The checklist's C2 part adds "restart `torsion serve` after connect" and a step to confirm the coder's
    `disallowedTools` hides `Agent`.
- [ ] **Step 6: Verify.** `cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings &&
  cargo test --workspace`. Expected: all pass.
- [ ] **Step 7: Commit and open the PR.** Commit `feat(cli): torsion connect claude-code, with the feature-loss
  prompt`, push, and open a PR into `main` titled "Agent connect C2: Claude Code through Torsion". Wait for green
  CI.

### Task 6: C2 live gate (author's machine)

**Files:**
- Modify: `docs/perf/2026-12-agent-connect-live-checklist.md` (results)

- [ ] **Step 1:** The author runs the checklist's C2 part on a subscription login:
  - `torsion connect claude-code`, then restart `torsion serve`;
  - a plain question with no coder;
  - the success-criteria task;
  - `--undo` and the baseline run.

  Record whether the coder was delegated to, whether the review happened, frontier output tokens in both runs,
  any 4xx/5xx in Claude Code, and whether `CLAUDE_CODE_MAX_CONTEXT_TOKENS` moved the coder's compaction point
  (spec §10 c).
- [ ] **Step 2:** If frontier output did not drop by at least half, record why and propose changes to
  `assets/coder/` texts or a `SubagentStop` review hook (spec §5.5) before C3.
- [ ] **Step 3: Commit** `docs(perf): C2 live run of torsion connect claude-code`.
