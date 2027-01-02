//! The prefix cache and the server on the real `qwen4exp` / `cuda` engine.
//!
//! Ignored by default: they need an NVIDIA GPU (sm_80 or newer), a `cuda` build, and the Qwen4 35B-A3B
//! `UD-Q4_K_M` GGUF shard 1 named by `HYPERBURN_QWEN4_GGUF`. Run them in a release build:
//! `cargo test -p hyperburn-server --features cuda --release --test qwen4exp_gpu -- --ignored`.
//!
//! Each holds `GPU` while it runs: one instance fits.
#![cfg(feature = "cuda")]

mod common;

use std::net::SocketAddr;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use common::{post_json, request};
use hyperburn_runtime::{
    Costs, Finish, GenRequest, Kept, KeptFiles, ModelStamp, PrefixCache, RuntimeError, Sampling,
    generate, generate_with, greedy_reference,
};
use hyperburn_server::placement::{PlaceRequest, place};
use hyperburn_server::{
    AppState, Event, ModelSource, ModelSpec, ServeError, ServerConfig, serve_until,
};
use hyperburn_sys::engine::{Engine, EngineDesc, NativeEngine, Status};
use hyperburn_sys::plugin::CudaPlugin;
use serde_json::{Value, json};

static GPU: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn gguf() -> PathBuf {
    std::env::var_os("HYPERBURN_QWEN4_GGUF")
        .map(PathBuf::from)
        .expect("set HYPERBURN_QWEN4_GGUF to shard 1 of the Qwen4 35B-A3B GGUF")
}

fn qwen4exp() -> EngineDesc {
    CudaPlugin::load()
        .expect("hyperburn_cuda plugin loads")
        .engines()
        .into_iter()
        .find(|d| d.name() == "qwen4exp")
        .expect("the CUDA plugin lists the qwen4exp engine")
}

/// The engine with the default settings, placed as the server places it.
fn create(ctx: usize) -> NativeEngine {
    create_with(ctx, &[])
}

/// The same with these settings.
fn create_with(ctx: usize, set: &[(&str, i32)]) -> NativeEngine {
    let desc = qwen4exp();
    let mut tunables: Vec<i32> = desc.tunables().iter().map(|t| t.default).collect();
    for (name, value) in set {
        let i = desc.tunables().iter().position(|t| t.name == *name);
        tunables[i.expect("a setting of the engine")] = *value;
    }
    let want = PlaceRequest {
        ctx,
        tunables: &tunables,
        ram_safety: hyperburn_plan::RAM_SAFETY_BYTES,
        ..PlaceRequest::default()
    };
    let p = place(&desc, &gguf(), &hyperburn_hw::detect, &want)
        .expect("a placement")
        .expect("the model has experts");
    desc.create_with(
        &gguf(),
        p.plan.ctx as usize,
        &p.tunables,
        Some(&p.placement),
        Some(p.io.clone()),
    )
    .expect("qwen4exp engine creates")
}

/// The tokens of all reference prompts, one after the other.
fn text() -> Vec<i32> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/data/qwen4_35b_reference.json");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).expect("the reference"))
        .expect("reference is JSON");
    v["tasks"]
        .as_array()
        .expect("tasks")
        .iter()
        .flat_map(|t| t["prompt_tokens"].as_array().expect("prompt tokens"))
        .map(|t| t.as_i64().expect("token id") as i32)
        .collect()
}

fn req(prompt: &[i32], max_new: usize) -> GenRequest<'_> {
    GenRequest {
        prompt,
        max_new,
        stop: &[],
        reuse: None,
        sampling: None,
    }
}

/// Agents' requests, one after the other through one cache, get the tokens that each would get from a fresh engine:
/// a session that grows by messages, by one token or not at all, two sessions by turns, one after an unrelated
/// request, and one after a request that was cancelled. Each uses the longest prefix that is still there.
#[tokio::test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
async fn sessions_through_the_cache_equal_fresh_ones() {
    let _gpu = GPU.lock().await;
    let mut e = create(8192);
    let text = text();
    const NEW: usize = 24;
    let cat = |parts: &[&[i32]]| parts.concat();
    let system = &text[..400];
    let a1 = cat(&[system, &text[1000..1300]]);
    let a2 = cat(&[&a1, &text[1300..1450]]);
    let a3 = cat(&[&a2, &text[1450..1451]]);
    let b1 = cat(&[system, &text[2000..2090]]);
    let b2 = cat(&[&b1, &text[2090..2097]]);
    let other = &text[3000..3500];
    // A reply sent back as it was, by itself and with a new message after it.
    let reply = generate(&mut e, &req(&a1, NEW), &mut |_| ControlFlow::Continue(()));
    let reply = reply.expect("a reply").tokens;
    let c1 = cat(&[&a1, &reply]);
    let c2 = cat(&[&c1, &text[1300..1450]]);
    let kept = a1.len() + NEW - 1;

    // Prompt, snapshot points, whether it is cancelled after 5 tokens, and the prefix it finds.
    type Request<'a> = (&'a str, &'a [i32], Vec<usize>, bool, usize);
    let requests: Vec<Request> = vec![
        ("a session", &a1, vec![400, 697], false, 0),
        ("the same prompt", &a1, vec![400, 697], false, 697),
        ("its reply", &c1, vec![400, 697], false, kept),
        ("the first prompt again", &a1, vec![400, 697], false, 697),
        ("its reply and more", &c2, vec![400, 871], false, kept),
        ("new messages", &a2, vec![400, 700, 847], false, 697),
        // With a point where the last prompt ended: one token is left to read, and then none beyond the snapshot.
        ("one more token", &a3, vec![400, 850], false, 847),
        ("that prompt again", &a3, vec![400, 850], false, 850),
        ("without its last token", &a2, vec![400, 847], false, 847),
        ("a second session", &b1, vec![400, 487], false, 400),
        ("cancelled", &b2, vec![400, 490, 494], true, 487),
        ("after that", &b2, vec![400, 490, 494], false, 494),
        ("the first session", &a3, vec![400, 850], false, 400),
        ("and the second", &b2, vec![400, 494], false, 400),
        ("an unrelated prompt", other, vec![100, 497], false, 0),
        ("the first after that", &a2, vec![400, 847], false, 0),
    ];
    let fresh: Vec<Vec<i32>> = requests
        .iter()
        .map(|(_, prompt, ..)| {
            generate(
                &mut e,
                &req(prompt, NEW),
                &mut |_| ControlFlow::Continue(()),
            )
            .expect("fresh")
            .tokens
        })
        .collect();

    let slots = e.info().n_snapshot_slots;
    assert!(slots >= 4, "{slots} slots");
    let mut cache = PrefixCache::new(slots);
    let mut total_drafted = 0;
    for ((what, prompt, points, cancelled, finds), want) in requests.into_iter().zip(&fresh) {
        let mut emitted = 0;
        let got = cache
            .generate(&mut e, &req(prompt, NEW), &points, &mut |toks| {
                emitted += toks.len();
                if cancelled && emitted >= 5 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap_or_else(|err| panic!("{what}: {err}"));
        println!(
            "{what}: {} tokens, {} of them cached, first token after {:.0} ms (drafted {}, accepted {})",
            prompt.len(),
            got.cached_tokens,
            got.out.prompt_ms,
            got.out.stats.drafted,
            got.out.stats.accepted,
        );
        assert_eq!(got.cached_tokens, finds, "{what}");
        total_drafted += got.out.stats.drafted;
        if cancelled {
            assert_eq!(got.out.finish, Finish::Cancelled, "{what}");
            assert!(
                got.out.tokens.len() >= 5 && got.out.tokens.len() < NEW,
                "{what}: cancelled with {} tokens",
                got.out.tokens.len()
            );
            assert!(
                got.out.stats.drafted > 0,
                "{what}: cancelled request must run speculative rounds"
            );
            assert_eq!(got.out.tokens, want[..got.out.tokens.len()], "{what}");
        } else {
            assert_eq!(got.out.tokens, *want, "{what}");
        }
    }
    assert!(total_drafted > 0, "sessions must draft speculatively");
}

/// Experts move into the KV cache's memory behind a short prompt. The prefixes that lay there are gone: the cache does
/// not ask for them. If the short prompt went past the cache, the engine refuses them, and the request after that error
/// starts afresh.
#[tokio::test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
async fn prefixes_under_experts_are_read_again() {
    let _gpu = GPU.lock().await;
    let mut e = create(8192);
    let text = text();
    let long = &text[..5000];
    let short = &text[5000..5300];
    let points = [400, 4900];
    const NEW: usize = 48;
    let go_on = &mut |_: &[i32]| ControlFlow::Continue(());
    let want = generate(&mut e, &req(long, NEW), go_on)
        .expect("fresh")
        .tokens;
    let want_short = generate(&mut e, &req(short, NEW), go_on)
        .expect("fresh")
        .tokens;

    let mut cache = PrefixCache::new(e.info().n_snapshot_slots);
    let ask = |cache: &mut PrefixCache, e: &mut NativeEngine, prompt: &[i32]| {
        cache.generate(e, &req(prompt, NEW), &points, &mut |_| {
            ControlFlow::Continue(())
        })
    };
    for (prompt, finds, want) in [
        (long, 0, &want),
        (long, 4900, &want),
        (short, 0, &want_short),
        (long, 0, &want),
    ] {
        let got = ask(&mut cache, &mut e, prompt).expect("a reply");
        assert_eq!(got.cached_tokens, finds, "{} tokens", prompt.len());
        assert_eq!(got.out.tokens, *want, "{} tokens", prompt.len());
    }

    generate(&mut e, &req(short, NEW), go_on).expect("past the cache");
    match ask(&mut cache, &mut e, long) {
        Err(RuntimeError::Engine(err)) => assert_eq!(err.status, Status::Invalid, "{err}"),
        other => panic!("the engine restored what experts lie over: {other:?}"),
    }
    let got = ask(&mut cache, &mut e, long).expect("the cache was cleared");
    assert_eq!((got.cached_tokens, got.out.tokens), (0, want));
}

/// Two agents in turn, each of whose conversations leaves the engine and comes back, get what a fresh engine gives:
/// every reply, with drafts, greedy and sampled, and at the end every bit of the state. In each KV format, and with KV
/// entries in RAM. No conversation ends at a multiple of 4.
#[tokio::test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
async fn kept_conversations_equal_ones_that_never_left() {
    let _gpu = GPU.lock().await;
    const NEW: usize = 48;
    const SYSTEM: usize = 1501;
    let text = text();
    let go_on = &mut |_: &[i32]| ControlFlow::Continue(());
    let sampling = |turn: usize| {
        (turn % 2 == 1).then_some(Sampling {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            seed: turn as u64,
        })
    };
    for set in [
        &[("kv_mode", 1)][..],
        &[("kv_mode", 0)],
        &[("kv_mode", 2)],
        &[("kv_mode", 1), ("kv_vram_mib", 48)],
    ] {
        let mut e = create_with(8192, set);
        // Each agent's turns on a fresh engine: the prompt, where its last message begins, and the reply.
        let mut turns: Vec<(Vec<i32>, usize, GenRequest<'static>, Vec<i32>)> = Vec::new();
        let mut own = [
            [&text[..SYSTEM], &text[2000..4302]].concat(),
            [&text[..SYSTEM], &text[4500..5603]].concat(),
        ];
        for turn in 0..3 {
            for (agent, prompt) in own.iter_mut().enumerate() {
                let r = GenRequest {
                    prompt: &[],
                    sampling: sampling(turn),
                    ..req(&[], NEW)
                };
                let out = generate(
                    &mut e,
                    &GenRequest {
                        prompt,
                        ..r.clone()
                    },
                    go_on,
                );
                let reply = out.expect("fresh").tokens;
                let replied = if turn == 0 { 0 } else { prompt.len() - 31 };
                turns.push((prompt.clone(), replied, r, reply.clone()));
                prompt.extend(&reply);
                let at = 700 * turn + 100 * agent;
                prompt.extend(&text[at..at + 31]);
            }
        }

        let mut cache = PrefixCache::new(e.info().n_snapshot_slots).with_kept(Kept::new(1 << 30));
        let mut drafted = 0;
        for (i, (prompt, replied, r, want)) in turns.iter().enumerate() {
            let points = [SYSTEM, prompt.len() - 3];
            let r = GenRequest {
                prompt,
                ..r.clone()
            };
            let got = cache.generate(&mut e, &r, &points, go_on).expect("a reply");
            cache.finish(&mut e).expect("the end of the reply");
            println!(
                "{set:?}, turn {i}: {} tokens, {} of them cached, {:.0} ms, {:.0} of them for the change; {:?}",
                prompt.len(),
                got.cached_tokens,
                got.out.prompt_ms,
                got.keep_ms,
                cache.kept()
            );
            // All up to the last reply, whose last token the engine had not read.
            let finds = [0, SYSTEM].get(i).copied().unwrap_or(replied.max(&1) - 1);
            assert_eq!(got.cached_tokens, finds, "{set:?}, turn {i}");
            assert_eq!(got.out.tokens, *want, "{set:?}, turn {i}");
            drafted += got.out.stats.drafted;
        }
        assert!(drafted > 0, "{set:?}: no drafts");

        // The state now, and that after a fresh prefill of the same tokens.
        let (prompt, _, _, reply) = turns.last().unwrap();
        let held = [prompt.as_slice(), &reply[..NEW - 1]].concat();
        let state = |e: &mut NativeEngine, slot: usize| {
            let mut kv = vec![0; e.kv_bytes(0, held.len()).expect("a size")];
            e.kv_save(0, held.len(), &mut kv).expect("the KV entries");
            let mut recurrent = vec![0; e.info().slot_bytes];
            e.slot_save(slot, &mut recurrent).expect("the state");
            (kv, recurrent)
        };
        let lens = cache.slot_lens();
        let slot = lens.iter().position(|l| *l == Some(held.len()));
        let got = state(&mut e, slot.expect("the end of the last reply"));
        e.prefill(&held, 0, &[], false).expect("prefill");
        e.snapshot(0).expect("snapshot");
        let want = state(&mut e, 0);
        assert!(got.0 == want.0, "{set:?}: other KV entries");
        assert!(got.1 == want.1, "{set:?}: another recurrent state");
    }
}

struct Qwen4;

impl ModelSource for Qwen4 {
    fn resolve(&self, name: &str) -> Result<ModelSpec, ServeError> {
        if name != "qwen4" {
            return Err(ServeError::UnknownModel(name.into()));
        }
        Ok(ModelSpec {
            name: name.into(),
            gguf: gguf(),
            engine: qwen4exp(),
        })
    }

    fn list(&self) -> Vec<String> {
        vec!["qwen4".into()]
    }
}

/// A running server: its address, what stops it, and its task.
async fn start(
    cfg: &ServerConfig,
    state: AppState,
) -> (
    SocketAddr,
    Arc<tokio::sync::Notify>,
    tokio::task::JoinHandle<Result<(), ServeError>>,
) {
    let listener = hyperburn_server::bind(cfg).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(tokio::sync::Notify::new());
    let stopped = stop.clone();
    let server = tokio::spawn(serve_until(
        listener,
        state,
        move || {
            let stopped = stopped.clone();
            async move { stopped.notified().await }
        },
        Duration::from_secs(60),
        || (),
    ));
    (addr, stop, server)
}

/// A client that leaves in the middle of a speculative answer changes nothing for its next request, which finds the
/// prefix the two share.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
async fn a_request_after_a_disconnect_equals_a_fresh_one() {
    let _gpu = GPU.lock().await;
    let cfg = ServerConfig {
        port: 0,
        ctx: 8192,
        ..ServerConfig::default()
    };
    let tracking = Arc::new(AtomicBool::new(false));
    let prev_total = Arc::new(AtomicUsize::new(0));
    let spec_jumps = Arc::new(AtomicUsize::new(0));
    let saw_gone = Arc::new(AtomicBool::new(false));
    let (t_flag, p_tot, s_jmp, s_gone) = (
        tracking.clone(),
        prev_total.clone(),
        spec_jumps.clone(),
        saw_gone.clone(),
    );
    let state = AppState::with_hook(
        &cfg,
        Arc::new(Qwen4),
        Arc::new(move |ev| {
            if !t_flag.load(Ordering::Relaxed) {
                return;
            }
            match ev {
                Event::Started => p_tot.store(0, Ordering::Relaxed),
                Event::Tokens { total, gone } => {
                    let prev = p_tot.swap(total, Ordering::Relaxed);
                    if total > prev + 1 {
                        s_jmp.fetch_add(1, Ordering::Relaxed);
                    }
                    if gone() {
                        s_gone.store(true, Ordering::Relaxed);
                    }
                }
                _ => {}
            }
        }),
    )
    .unwrap();
    let (addr, stop, server) = start(&cfg, state).await;

    let r = request(addr, "GET", "/hyperburn/stats", None).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json().await, json!({"loaded": false}));

    let ask = |question: &str, max_tokens: u32| {
        json!({"model": "qwen4", "temperature": 0, "max_tokens": max_tokens, "messages": [
            {"role": "system", "content": "You are a terse assistant for a Rust code base. ".repeat(12)},
            {"role": "user", "content": question}]})
    };
    let body = ask("Name three traits of the standard library.", 40);
    let (status, fresh) = post_json(addr, "/v1/chat/completions", &body).await;
    assert_eq!(status, 200, "{fresh}");
    let cached = |v: &Value| {
        v["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
    };
    assert_eq!(cached(&fresh), 0);

    // Check /hyperburn/stats on live MoE engine: per-layer tier hits, bytes moved, stall and CPU time.
    let r = request(addr, "GET", "/hyperburn/stats", None).await;
    assert_eq!(r.status, 200);
    let st = r.json().await;
    assert_eq!(st["loaded"], true, "{st}");
    assert_eq!(st["model"], "qwen4");
    assert_eq!(st["engine"], "qwen4exp");
    assert!(st["vram_bytes"].as_u64().unwrap() > 0);
    let ex = &st["experts"];
    let total_hits = ex["hits"]["vram"].as_u64().unwrap()
        + ex["hits"]["ram"].as_u64().unwrap()
        + ex["hits"]["file"].as_u64().unwrap();
    assert!(total_hits > 0, "expected expert hits: {st}");
    assert!(ex["stall_ms"].as_f64().unwrap() >= 0.0);
    assert!(ex["cpu_ms"].as_f64().unwrap() >= 0.0);
    assert!(ex["bytes_in"]["ram"].is_u64() && ex["bytes_in"]["file"].is_u64());
    let layers = ex["layers"].as_array().expect("per-layer stats");
    assert_eq!(layers.len(), 41, "40 trunk + 1 draft MoE layer");
    let rate_sum = layers[0]["hit_rate"]["vram"].as_f64().unwrap()
        + layers[0]["hit_rate"]["ram"].as_f64().unwrap()
        + layers[0]["hit_rate"]["file"].as_f64().unwrap();
    assert!(
        (rate_sum - 1.0).abs() < 1e-6,
        "layer 0 hit rates should sum to 1: {rate_sum}"
    );

    tracking.store(true, Ordering::Relaxed);
    let mut long = ask("Explain ownership at length.", 2000);
    long["stream"] = json!(true);
    let mut left = request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&long.to_string()),
    )
    .await;
    // Wait until real speculative rounds (multi-token jumps) are under way, then drop the client mid-stream.
    for i in 0..32 {
        left.next_event().await.expect("an event of the answer");
        if i >= 5 && spec_jumps.load(Ordering::Relaxed) > 0 {
            break;
        }
    }
    assert!(
        spec_jumps.load(Ordering::Relaxed) > 0,
        "streaming request did not accept any speculative drafts before disconnect"
    );
    drop(left);

    let (status, again) = post_json(addr, "/v1/chat/completions", &body).await;
    assert_eq!(status, 200, "{again}");
    assert!(cached(&again) > 0, "{again}");
    assert_eq!(again["choices"], fresh["choices"]);
    assert!(
        saw_gone.load(Ordering::Relaxed),
        "disconnect was not observed during streaming generation"
    );

    // The engine is gone before the next test makes one.
    stop.notify_one();
    server.await.unwrap().unwrap();
}

/// The server with `serve.keep_ram` set: of two agents in turn, each has only its new message read, and gets the reply
/// that it gets with nobody else there.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
async fn agents_in_turn_have_only_their_new_messages_read() {
    let _gpu = GPU.lock().await;
    let cfg = ServerConfig {
        port: 0,
        ctx: 8192,
        keep_ram: Some(1_000_000_000),
        ..ServerConfig::default()
    };
    let state = AppState::new(&cfg, Arc::new(Qwen4)).unwrap();
    let (addr, stop, server) = start(&cfg, state).await;
    // Sends the conversation and appends the reply as it came. Returns its text, and the prompt's tokens and how many
    // of them were cached.
    let ask = async |messages: &mut Vec<Value>| {
        let body =
            json!({"model": "qwen4", "temperature": 0, "max_tokens": 60, "messages": messages});
        let (status, v) = post_json(addr, "/v1/chat/completions", &body).await;
        assert_eq!(status, 200, "{v}");
        let usage = &v["usage"];
        let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64();
        let message = v["choices"][0]["message"].clone();
        messages.push(message.clone());
        (
            message,
            usage["prompt_tokens"].as_u64().unwrap(),
            cached.unwrap(),
        )
    };
    let user = |text: &str| json!({"role": "user", "content": text});
    let open = |question: &str| {
        let system = "You are a terse assistant for a Rust code base. ".repeat(150);
        vec![
            json!({"role": "system", "content": system}),
            user(&format!(
                "{} {question}",
                "Read the whole question. ".repeat(250)
            )),
        ]
    };
    let questions = ["What is a trait?", "What is a lifetime?"];
    const MORE: &str = "Go on.";

    // Each alone. The second turn goes on from the engine's own state.
    let mut alone = Vec::new();
    for q in questions {
        let mut chat = open(q);
        let first = ask(&mut chat).await;
        chat.push(user(MORE));
        let second = ask(&mut chat).await;
        alone.push([first.0, second.0]);
    }
    // The other one's conversation in between, each time.
    let mut chats = questions.map(open);
    for turn in 0..2 {
        for (chat, alone) in chats.iter_mut().zip(&alone) {
            if turn > 0 {
                chat.push(user(MORE));
            }
            let (reply, prompt, cached) = ask(chat).await;
            println!("turn {turn}: prompt {prompt}, cached {cached}");
            assert_eq!(reply, alone[turn]);
            // Both share the system prompt. After that all but the new message is there.
            let new = prompt - cached;
            let most = if turn > 0 { 30 } else { 1300 };
            assert!(prompt > 2500 && new < most, "{new} of {prompt} tokens read");
        }
    }
    stop.notify_one();
    server.await.unwrap().unwrap();
}

/// Speculative decoding through `generate_with` equals plain `greedy_reference` token for token on all six coding
/// prompts for 256 tokens (thinking on and off), and fills `max_seq` exactly without exceeding it.
#[tokio::test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
async fn speculative_generate_equals_greedy_reference_and_fills_max_seq() {
    let _gpu = GPU.lock().await;
    let file = hyperburn_gguf::GgufFile::open(&gguf()).expect("open GGUF");
    let tok = hyperburn_tokenizer::Tokenizer::from_gguf(&file).expect("tokenizer");
    let template = hyperburn_tokenizer::ChatTemplate::from_gguf(&file).expect("chat template");
    let suite: Value =
        serde_json::from_str(include_str!("../../../bench/data/coding_prompts.json"))
            .expect("coding prompts JSON");
    let tasks = suite["tasks"].as_array().expect("tasks");
    assert_eq!(tasks.len(), 6);

    let mut prompts = Vec::new();
    for think in [true, false] {
        for task in tasks {
            let name = task["name"].as_str().expect("name").to_string();
            let messages = task["messages"].as_array().expect("messages");
            let rendered = template
                .render(messages, None, &json!({"enable_thinking": think}))
                .expect("render");
            prompts.push((name, think, tok.encode(&rendered)));
        }
    }

    const N_GEN: usize = 256;
    let mut implement_prompt = Vec::new();
    let mut implement_want = Vec::new();
    let mut costs = Costs::default();
    {
        let mut e = create(32768);
        assert!(e.info().has_mtp, "qwen4exp has an MTP draft layer");
        for (name, think, ids) in &prompts {
            let t0 = Instant::now();
            let want = greedy_reference(&mut e, ids, N_GEN).expect("greedy_reference");
            let greedy_s = t0.elapsed().as_secs_f64();
            let got = generate_with(&mut e, &req(ids, N_GEN), &mut costs, &mut |_| {
                ControlFlow::Continue(())
            })
            .expect("generate_with");
            assert_eq!(got.finish, Finish::Length, "{name} think={think}");
            assert_eq!(
                got.tokens, want,
                "{name} think={think}: speculative output differs from greedy_reference"
            );
            assert!(
                got.stats.rounds > 0 && got.stats.drafted > 0 && got.stats.accepted > 0,
                "{name} think={think}: expected speculative drafts ({:?})",
                got.stats
            );
            println!(
                "{name:12} think={think:<5} | greedy {greedy_s:.1}s | spec {:.1} tok/s | mean_draft {:.2} acc {:.2}",
                (got.tokens.len() - 1) as f64 * 1000.0 / got.decode_ms,
                got.stats.mean_draft,
                got.stats.acceptance,
            );
            if name == "implement" && *think {
                implement_prompt = ids.clone();
                implement_want = want;
            }
        }
    }

    // Fill `max_seq` exactly: rounds near the end shorten their drafts and the output ends with `Finish::Length`.
    const FILL_NEW: usize = 64;
    let max_seq = implement_prompt.len() + FILL_NEW;
    let mut e = create(max_seq);
    assert_eq!(e.info().max_seq, max_seq);
    let got = generate_with(
        &mut e,
        &req(&implement_prompt, FILL_NEW),
        &mut costs,
        &mut |_| ControlFlow::Continue(()),
    )
    .expect("generate up to max_seq");
    assert_eq!(got.finish, Finish::Length);
    assert_eq!(got.tokens, implement_want[..FILL_NEW]);
    assert!(got.stats.drafted > 0);
    let err = generate_with(
        &mut e,
        &req(&implement_prompt, FILL_NEW + 1),
        &mut costs,
        &mut |_| ControlFlow::Continue(()),
    )
    .expect_err("one token past max_seq must be refused");
    assert_eq!(
        err,
        RuntimeError::ContextLength {
            prompt: implement_prompt.len(),
            max_new: FILL_NEW + 1,
            max_seq,
        }
    );
}

/// What a client sends back is the text of a reply, split into reasoning, content and tool calls. Rendered into the
/// next prompt it must be the tokens the model made, or the state at the end of the reply serves nothing: of each
/// request only the new message and the template's tokens around it are read.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
async fn replies_come_back_as_the_same_tokens() {
    let _gpu = GPU.lock().await;
    let cfg = ServerConfig {
        port: 0,
        ctx: 8192,
        ..ServerConfig::default()
    };
    let state = AppState::new(&cfg, Arc::new(Qwen4)).unwrap();
    let (addr, stop, server) = start(&cfg, state).await;
    let file = hyperburn_gguf::GgufFile::open(&gguf()).expect("open GGUF");
    let tok = hyperburn_tokenizer::Tokenizer::from_gguf(&file).expect("tokenizer");

    // Asks for the next reply and appends it to `messages` as it came. `added`: the text of the new prompt after the
    // last reply. None for a first request.
    let ask = async |messages: &mut Vec<Value>, tools: &Value, added: Option<String>| {
        let mut body =
            json!({"model": "qwen4", "temperature": 0, "max_tokens": 1500, "messages": messages});
        if !tools.is_null() {
            body["tools"] = tools.clone();
        }
        let (status, v) = post_json(addr, "/v1/chat/completions", &body).await;
        assert_eq!(status, 200, "{v}");
        let usage = &v["usage"];
        let prompt = usage["prompt_tokens"].as_u64().unwrap() as usize;
        let cached = usage["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap() as usize;
        println!(
            "prompt {prompt}, cached {cached}, reply {}, {}",
            usage["completion_tokens"], v["choices"][0]["finish_reason"]
        );
        let new = added.map_or(prompt, |text| tok.encode(&text).len());
        assert_eq!(prompt - cached, new, "after {messages:#?}");
        let message = v["choices"][0]["message"].clone();
        messages.push(message.clone());
        message
    };
    const NEXT: &str = "<|im_end|>\n<|im_start|>assistant\n<think>";

    let mut chat = vec![json!({"role": "system", "content": "You are a terse coding assistant."})];
    let questions = [
        "Write a Python one-liner that reverses a string.",
        "Now make it a function with a docstring.",
        "Add two asserts that test it.",
    ];
    for (i, q) in questions.into_iter().enumerate() {
        chat.push(json!({"role": "user", "content": q}));
        let added = format!("<|im_end|>\n<|im_start|>user\n{q}{NEXT}");
        let reply = ask(&mut chat, &Value::Null, (i > 0).then_some(added)).await;
        assert!(!reply["reasoning_content"].as_str().unwrap().is_empty());
        assert!(!reply["content"].as_str().unwrap().is_empty());
    }

    // Arguments of four kinds: text, text of several lines, a number, and JSON.
    let function = |name: &str, properties: Value| {
        json!({"type": "function", "function": {"name": name, "description": name,
            "parameters": {"type": "object", "properties": properties}}})
    };
    let tools = json!([
        function(
            "todo",
            json!({"items": {"type": "array", "items": {"type": "object", "properties": {
                "text": {"type": "string"}, "done": {"type": "boolean"}}}}})
        ),
        function(
            "read",
            json!({"path": {"type": "string"}, "limit": {"type": "number"}})
        ),
        function(
            "write",
            json!({"path": {"type": "string"}, "text": {"type": "string"}})
        ),
    ]);
    let main = "def total(xs):\n    s = 0\n    for x in xs:\n        s = x\n    return s\n";
    let mut work = vec![
        json!({"role": "system", "content": "You are a coding agent. Call one tool at a time: todo with a list of two \
            open tasks, then read with a limit of 200, then write with the whole new file."}),
        json!({"role": "user", "content": "main.py adds numbers but returns the wrong total. Fix it."}),
    ];
    let mut added = None;
    for (step, name) in ["todo", "read", "write"].into_iter().enumerate() {
        let reply = ask(&mut work, &tools, added).await;
        let calls = reply["tool_calls"].as_array().expect("a tool call");
        assert_eq!(calls.len(), 1, "step {step}: {reply:#}");
        assert_eq!(calls[0]["function"]["name"], name, "step {step}: {reply:#}");
        if name == "read" {
            let args = calls[0]["function"]["arguments"].as_str().unwrap();
            assert!(args.contains(r#""limit":200"#), "{args}");
        }
        let result = if name == "read" { main } else { "ok" };
        work.push(json!({"role": "tool", "tool_call_id": calls[0]["id"], "content": result}));
        added = Some(format!("<|im_end|>\n<|im_start|>tool\n{result}\n{NEXT}"));
    }
    ask(&mut work, &tools, added).await;

    // The engine is gone before the next test makes one.
    stop.notify_one();
    server.await.unwrap().unwrap();
}

/// Conversations persisted on the SSD survive switches and a full engine/server restart across all KV formats (and
/// tiered KV in RAM), producing bit-identical replies and states, and measuring 10,000-token SSD switch latency
/// (in-process, after restart, and miss cost).
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
async fn ssd_kept_conversations_survive_restart_and_measure_10k_switch() {
    let _gpu = GPU.lock().await;
    const NEW: usize = 32;
    const SYSTEM: usize = 1501;
    let text = text();
    let go_on = &mut |_: &[i32]| ControlFlow::Continue(());
    let gguf_path = gguf();
    let shards = hyperburn_gguf::GgufModel::open(&gguf_path)
        .expect("open GGUF model")
        .shards;
    let stamp = ModelStamp::from_files(&shards).expect("model stamp");

    // 1. All KV formats + tiered KV: switch + restart produces bit-identical replies and state.
    for set in [
        &[("kv_mode", 1)][..],
        &[("kv_mode", 0)],
        &[("kv_mode", 2)],
        &[("kv_mode", 1), ("kv_vram_mib", 48)],
    ] {
        let dir = tempfile::tempdir().unwrap();
        let conv_dir = dir.path().join("conversations");
        let a1 = [&text[..SYSTEM], &text[2000..4302]].concat();
        let b1 = [&text[..SYSTEM], &text[4500..5603]].concat();
        let (a2, b2, want_a2, want_b2, want_kv, want_slot);
        {
            let mut e = create_with(8192, set);
            let kf = KeptFiles::open(
                conv_dir.clone(),
                4 << 30,
                stamp.clone(),
                e.info().state_format.clone(),
            );
            let mut cache = PrefixCache::new(e.info().n_snapshot_slots).with_kept_files(kf);
            let ra1 = cache
                .generate(&mut e, &req(&a1, NEW), &[SYSTEM, a1.len() - 3], go_on)
                .unwrap();
            cache.finish(&mut e).unwrap();
            let rb1 = cache
                .generate(&mut e, &req(&b1, NEW), &[SYSTEM, b1.len() - 3], go_on)
                .unwrap();
            cache.finish(&mut e).unwrap();
            // Unload hook writes active conversation B to SSD too (A was written on switch to B).
            cache.save_current(&mut e).unwrap();
            assert_eq!(cache.kept_files().unwrap().count(), 2);

            a2 = [a1.as_slice(), &ra1.out.tokens, &text[700..731]].concat();
            b2 = [b1.as_slice(), &rb1.out.tokens, &text[800..831]].concat();
            want_a2 = generate(&mut e, &req(&a2, NEW), go_on).unwrap().tokens;
            want_b2 = generate(&mut e, &req(&b2, NEW), go_on).unwrap().tokens;
            let held = [b2.as_slice(), &want_b2[..NEW - 1]].concat();
            e.prefill(&held, 0, &[], false).unwrap();
            e.snapshot(0).unwrap();
            let mut kv = vec![0; e.kv_bytes(0, held.len()).unwrap()];
            e.kv_save(0, held.len(), &mut kv).unwrap();
            let mut slot = vec![0; e.info().slot_bytes];
            e.slot_save(0, &mut slot).unwrap();
            want_kv = kv;
            want_slot = slot;
        }

        // Fresh engine + fresh KeptFiles pointing at the same folder (full restart).
        let mut e = create_with(8192, set);
        let kf = KeptFiles::open(
            conv_dir.clone(),
            4 << 30,
            stamp.clone(),
            e.info().state_format.clone(),
        );
        assert_eq!(
            kf.count(),
            2,
            "{set:?}: expected 2 conversations after restart"
        );
        let mut cache = PrefixCache::new(e.info().n_snapshot_slots).with_kept_files(kf);

        let ga2 = cache
            .generate(&mut e, &req(&a2, NEW), &[SYSTEM, a2.len() - 3], go_on)
            .unwrap();
        cache.finish(&mut e).unwrap();
        assert_eq!(ga2.cached_tokens, a1.len() + NEW - 1, "{set:?}: a2 cached");
        assert_eq!(ga2.out.tokens, want_a2, "{set:?}: a2 tokens");

        let gb2 = cache
            .generate(&mut e, &req(&b2, NEW), &[SYSTEM, b2.len() - 3], go_on)
            .unwrap();
        cache.finish(&mut e).unwrap();
        assert_eq!(gb2.cached_tokens, b1.len() + NEW - 1, "{set:?}: b2 cached");
        assert_eq!(gb2.out.tokens, want_b2, "{set:?}: b2 tokens");

        let held_len = b2.len() + NEW - 1;
        let slot_idx = cache
            .slot_lens()
            .iter()
            .position(|l| *l == Some(held_len))
            .expect("end slot");
        let mut got_kv = vec![0; e.kv_bytes(0, held_len).unwrap()];
        e.kv_save(0, held_len, &mut got_kv).unwrap();
        let mut got_slot = vec![0; e.info().slot_bytes];
        e.slot_save(slot_idx, &mut got_slot).unwrap();
        assert!(got_kv == want_kv, "{set:?}: SSD restored KV differs");
        assert!(got_slot == want_slot, "{set:?}: SSD restored state differs");
        println!(
            "SSD restart OK {set:?}: a2 keep_ms={:.1} b2 keep_ms={:.1}",
            ga2.keep_ms, gb2.keep_ms
        );
    }

    // 2. End-to-end HTTP server restart with keep_ram = 0, keep_ssd = 4 GiB.
    {
        let dir = tempfile::tempdir().unwrap();
        let conv_dir = dir.path().join("conversations");
        let cfg = ServerConfig {
            port: 0,
            ctx: 8192,
            keep_ram: Some(0),
            keep_ssd: 4 << 30,
            conversations_dir: Some(conv_dir.clone()),
            ..ServerConfig::default()
        };
        let user = |s: &str| json!({"role": "user", "content": s});
        let system = "You are a terse assistant for a Rust code base. ".repeat(150);
        let mut chat_a = vec![
            json!({"role": "system", "content": system}),
            user(&format!(
                "{} What is a trait?",
                "Read the whole question carefully. ".repeat(300)
            )),
        ];
        let mut chat_b = vec![
            json!({"role": "system", "content": system}),
            user(&format!(
                "{} What is a lifetime?",
                "Read the whole question carefully. ".repeat(300)
            )),
        ];

        // Server 1: run A then B, then shut down cleanly (unload saves B; switch saved A).
        {
            let state = AppState::new(&cfg, Arc::new(Qwen4)).unwrap();
            let (addr, stop, server) = start(&cfg, state).await;
            for chat in [&mut chat_a, &mut chat_b] {
                let body =
                    json!({"model": "qwen4", "temperature": 0, "max_tokens": 40, "messages": chat});
                let (status, v) = post_json(addr, "/v1/chat/completions", &body).await;
                assert_eq!(status, 200, "{v}");
                chat.push(v["choices"][0]["message"].clone());
            }
            stop.notify_one();
            server.await.unwrap().unwrap();
        }
        assert!(
            hyperburn_runtime::kept_files::is_dir_private(&conv_dir).unwrap(),
            "conversations folder must be private"
        );

        // Server 2 (restart): both A and B resume from SSD with < 30 new tokens each.
        {
            let state = AppState::new(&cfg, Arc::new(Qwen4)).unwrap();
            let (addr, stop, server) = start(&cfg, state).await;
            for (name, chat) in [("A", &mut chat_a), ("B", &mut chat_b)] {
                chat.push(user("Go on."));
                let body =
                    json!({"model": "qwen4", "temperature": 0, "max_tokens": 40, "messages": chat});
                let (status, v) = post_json(addr, "/v1/chat/completions", &body).await;
                assert_eq!(status, 200, "{v}");
                let prompt = v["usage"]["prompt_tokens"].as_u64().unwrap();
                let cached = v["usage"]["prompt_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap();
                let new = prompt - cached;
                println!("HTTP restart {name}: prompt={prompt}, cached={cached}, new={new}");
                assert!(
                    prompt > 2000 && new < 30,
                    "{name}: expected SSD hit after restart, read {new} of {prompt}"
                );
            }
            stop.notify_one();
            server.await.unwrap().unwrap();
        }
    }

    // 3. Measure 10,000-token switch from SSD (in-process, after restart, and miss cost).
    {
        let dir = tempfile::tempdir().unwrap();
        let conv_dir = dir.path().join("conversations");
        let a_10k: Vec<i32> = text.iter().copied().cycle().take(10_003).collect();
        let b_10k: Vec<i32> = text[2000..].iter().copied().cycle().take(10_003).collect();
        let c_miss: Vec<i32> = text[4000..].iter().copied().cycle().take(2048).collect();
        let (a_next, b_next);
        {
            let mut e = create_with(16384, &[("kv_mode", 1)]);
            let kf = KeptFiles::open(
                conv_dir.clone(),
                4 << 30,
                stamp.clone(),
                e.info().state_format.clone(),
            );
            let mut cache = PrefixCache::new(e.info().n_snapshot_slots).with_kept_files(kf);
            let ra = cache
                .generate(&mut e, &req(&a_10k, 16), &[1500, a_10k.len() - 3], go_on)
                .unwrap();
            cache.finish(&mut e).unwrap();
            // Switch to B (saves 10,018-tok A to SSD, finds nothing for B).
            let rb = cache
                .generate(&mut e, &req(&b_10k, 16), &[1500, b_10k.len() - 3], go_on)
                .unwrap();
            cache.finish(&mut e).unwrap();
            println!(
                "SSD_BENCH 10k save-only (A->B miss): keep_ms={:.1} prompt_ms={:.1}",
                rb.keep_ms, rb.out.prompt_ms
            );

            a_next = [a_10k.as_slice(), &ra.out.tokens, &text[100..250]].concat();
            b_next = [b_10k.as_slice(), &rb.out.tokens, &text[300..450]].concat();

            // In-process switch back to A (saves B, loads 10K A from SSD, prefills 151 new tokens).
            let ga = cache
                .generate(&mut e, &req(&a_next, 16), &[1500, a_next.len() - 3], go_on)
                .unwrap();
            cache.finish(&mut e).unwrap();
            assert_eq!(ga.cached_tokens, a_10k.len() + 15);
            println!(
                "SSD_BENCH 10k switch in-process (B->A save+load): keep_ms={:.1} prompt_ms={:.1} cached={}",
                ga.keep_ms, ga.out.prompt_ms, ga.cached_tokens
            );

            // Switch to C that finds nothing when A is already updated (saves grown A, miss on C).
            let gc = cache
                .generate(&mut e, &req(&c_miss, 16), &[c_miss.len() - 3], go_on)
                .unwrap();
            cache.finish(&mut e).unwrap();
            println!(
                "SSD_BENCH miss after grown A (incremental save + miss): keep_ms={:.1} prompt_ms={:.1}",
                gc.keep_ms, gc.out.prompt_ms
            );

            // Pure miss cost when nothing is saved (short current convo < 1024, lookup across disk entries).
            let short = &text[6000..6500];
            cache.generate(&mut e, &req(short, 16), &[], go_on).unwrap();
            cache.finish(&mut e).unwrap();
            let gm = cache
                .generate(&mut e, &req(&text[6500..7000], 16), &[], go_on)
                .unwrap();
            cache.finish(&mut e).unwrap();
            println!(
                "SSD_BENCH pure lookup miss (no save): keep_ms={:.3} prompt_ms={:.1}",
                gm.keep_ms, gm.out.prompt_ms
            );
        }

        // After restart: load 10K B from SSD on a cold engine (load-only, no prior convo to save).
        {
            let mut e = create_with(16384, &[("kv_mode", 1)]);
            let t_open = Instant::now();
            let kf = KeptFiles::open(
                conv_dir.clone(),
                4 << 30,
                stamp.clone(),
                e.info().state_format.clone(),
            );
            let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
            let mut cache = PrefixCache::new(e.info().n_snapshot_slots).with_kept_files(kf);
            let gb = cache
                .generate(&mut e, &req(&b_next, 16), &[1500, b_next.len() - 3], go_on)
                .unwrap();
            cache.finish(&mut e).unwrap();
            assert_eq!(gb.cached_tokens, b_10k.len() + 15);
            println!(
                "SSD_BENCH 10k switch after restart (load-only): open_ms={:.2} keep_ms={:.1} prompt_ms={:.1} cached={}",
                open_ms, gb.keep_ms, gb.out.prompt_ms, gb.cached_tokens
            );
        }
    }
}
