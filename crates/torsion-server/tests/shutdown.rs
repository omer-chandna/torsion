//! Stopping the server: the first stop signal (Ctrl-C) cancels the request in progress and shuts
//! down gracefully, joining the engine thread; a second signal, or the grace period running out,
//! quits at once.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::*;
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};
use tokio::time::timeout;
use torsion_server::{AppState, Event, Hook, serve_until};

/// A server under `serve_until` whose engine thread stops at its first tokens until `release`
/// is sent. `events` gets "tokens", "stopping" and "unloaded".
struct Held {
    addr: std::net::SocketAddr,
    stop: UnboundedSender<()>,
    release: std::sync::mpsc::Sender<()>,
    events: Receiver<&'static str>,
    quit: Arc<AtomicBool>,
    server: tokio::task::JoinHandle<Result<(), torsion_server::ServeError>>,
}

async fn held_server(grace: Duration) -> Held {
    let (ev_tx, events) = channel();
    let (release, go) = channel::<()>();
    let go = Mutex::new(go);
    let first = AtomicBool::new(true);
    let hook: Hook = Arc::new(move |e| match e {
        Event::Tokens { .. } if first.swap(false, Ordering::SeqCst) => {
            let _ = ev_tx.send("tokens");
            let _ = go.lock().unwrap().recv();
        }
        Event::Stopping => {
            let _ = ev_tx.send("stopping");
        }
        Event::Unloaded => {
            let _ = ev_tx.send("unloaded");
        }
        _ => {}
    });
    let cfg = config(8192);
    let listener = torsion_server::bind(&cfg).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = AppState::with_hook(&cfg, Arc::new(TestSource::new()), hook).unwrap();
    let (stop, stop_rx) = unbounded_channel::<()>();
    let stop_rx = Arc::new(tokio::sync::Mutex::new(stop_rx));
    let quit = Arc::new(AtomicBool::new(false));
    let q = quit.clone();
    let server = tokio::spawn(serve_until(
        listener,
        state,
        move || {
            let rx = stop_rx.clone();
            async move {
                rx.lock().await.recv().await;
            }
        },
        grace,
        move || q.store(true, Ordering::SeqCst),
    ));
    Held {
        addr,
        stop,
        release,
        events,
        quit,
        server,
    }
}

/// Waits for `what` on `events`, skipping others.
fn wait_for(events: &Receiver<&'static str>, what: &str) {
    loop {
        match events.recv_timeout(deadline()) {
            Ok(e) if e == what => return,
            Ok(_) => {}
            Err(e) => panic!("waiting for {what}: {e}"),
        }
    }
}

/// A request the toy answers with 95 tokens, streamed with usage.
fn long_stream() -> Value {
    json!({"model": "toy-a", "max_tokens": 4000, "stream": true,
           "stream_options": {"include_usage": true},
           "messages": [{"role": "user", "content": "a".repeat(50)}]})
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_signal_cancels_generation_and_joins_the_engine_thread() {
    // Left alone, the request runs to 95 tokens.
    let plain = start(config(8192), None).await;
    let mut whole = long_stream();
    whole["stream"] = json!(false);
    let (_, j) = post_json(plain, "/v1/chat/completions", &whole).await;
    assert_eq!(j["usage"]["completion_tokens"], 95, "{j}");

    let h = held_server(Duration::from_secs(60)).await;
    let addr = h.addr;
    let reply = tokio::spawn(async move {
        request(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&long_stream().to_string()),
        )
        .await
        .events()
        .await
    });
    wait_for(&h.events, "tokens");
    h.stop.send(()).unwrap();
    wait_for(&h.events, "stopping");
    h.release.send(()).unwrap();

    let events = timeout(deadline(), reply).await.unwrap().unwrap();
    assert_eq!(events.last().unwrap(), "[DONE]");
    let usage: Value = serde_json::from_str(&events[events.len() - 2]).unwrap();
    let n = usage["usage"]["completion_tokens"].as_u64().unwrap();
    assert!(n < 20, "generation went on to {n} tokens");

    let served = timeout(deadline(), h.server).await.unwrap().unwrap();
    assert!(served.is_ok(), "{served:?}");
    // Joined: the engine thread has ended, dropping the model on its way out.
    assert_eq!(h.events.try_recv(), Ok("unloaded"));
    assert!(!h.quit.load(Ordering::SeqCst));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_second_stop_signal_quits() {
    let h = held_server(Duration::from_secs(60)).await;
    let addr = h.addr;
    tokio::spawn(async move {
        request(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&long_stream().to_string()),
        )
        .await
        .events()
        .await
    });
    wait_for(&h.events, "tokens");
    h.stop.send(()).unwrap();
    wait_for(&h.events, "stopping");
    assert!(!h.quit.load(Ordering::SeqCst));
    h.stop.send(()).unwrap();
    timeout(deadline(), async {
        while !h.quit.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("a second signal quits");
    h.release.send(()).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shutdown_that_overruns_its_grace_quits() {
    let h = held_server(Duration::from_millis(300)).await;
    let addr = h.addr;
    tokio::spawn(async move {
        request(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&long_stream().to_string()),
        )
        .await
        .events()
        .await
    });
    wait_for(&h.events, "tokens");
    h.stop.send(()).unwrap();
    wait_for(&h.events, "stopping");
    timeout(deadline(), async {
        while !h.quit.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the grace period ends in a quit");
    h.release.send(()).unwrap();
}

/// A shutdown that finishes in time does not quit later.
#[tokio::test(flavor = "multi_thread")]
async fn a_finished_shutdown_does_not_quit_later() {
    let h = held_server(Duration::from_millis(300)).await;
    h.stop.send(()).unwrap();
    wait_for(&h.events, "stopping");
    let served = timeout(deadline(), h.server).await.unwrap().unwrap();
    assert!(served.is_ok(), "{served:?}");
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert!(!h.quit.load(Ordering::SeqCst));
    drop(h.release);
}
