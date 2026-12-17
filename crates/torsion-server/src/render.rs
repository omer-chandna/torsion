//! A response stream rendered from the engine's [`Msg`]s: each message becomes zero or more items (SSE events) in
//! a front door's wire format. Dropping the stream drops the receiver, which is how the engine thread learns the
//! client left.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::{Instant, Sleep};
use tokio_stream::Stream;

use crate::model::Msg;

/// What one message renders to, and whether the response is over after it.
pub(crate) struct Rendered<T> {
    pub items: Vec<T>,
    pub end: bool,
}

pub(crate) struct MsgStream<T, F> {
    rx: UnboundedReceiver<Msg>,
    pending: VecDeque<T>,
    render: F,
    ended: bool,
    ping: Option<Ping<T>>,
}

/// An item to send when no message has come for `every`, so the client knows the server is alive.
struct Ping<T> {
    every: Duration,
    sleep: Pin<Box<Sleep>>,
    make: fn() -> T,
}

impl<T, F: FnMut(Msg) -> Rendered<T>> MsgStream<T, F> {
    /// Starts with `first`, a message the handler already took off `rx`, if it took one.
    pub fn new(first: Option<Msg>, rx: UnboundedReceiver<Msg>, mut render: F) -> Self {
        let (pending, ended) = match first {
            Some(m) => {
                let r = render(m);
                (r.items.into(), r.end)
            }
            None => (VecDeque::new(), false),
        };
        Self {
            rx,
            pending,
            render,
            ended,
            ping: None,
        }
    }

    /// Sends `make()` whenever no message has come for `every`.
    pub fn with_ping(mut self, every: Duration, make: fn() -> T) -> Self {
        self.ping = Some(Ping {
            every,
            sleep: Box::pin(tokio::time::sleep(every)),
            make,
        });
        self
    }
}

impl<T: Unpin, F: FnMut(Msg) -> Rendered<T> + Unpin> Stream for MsgStream<T, F> {
    type Item = T;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<T>> {
        let this = self.get_mut();
        loop {
            if let Some(item) = this.pending.pop_front() {
                return Poll::Ready(Some(item));
            }
            if this.ended {
                return Poll::Ready(None);
            }
            match this.rx.poll_recv(cx) {
                Poll::Ready(Some(m)) => {
                    let r = (this.render)(m);
                    let sent = !r.items.is_empty();
                    this.pending.extend(r.items);
                    this.ended = r.end;
                    // Only bytes the client receives count: reasoning it never sees must not hold off pings.
                    if let Some(p) = &mut this.ping
                        && sent
                    {
                        let at = Instant::now() + p.every;
                        p.sleep.as_mut().reset(at);
                    }
                }
                Poll::Ready(None) => return Poll::Ready(None),
                Poll::Pending => {
                    if let Some(p) = &mut this.ping
                        && p.sleep.as_mut().poll(cx).is_ready()
                    {
                        let at = Instant::now() + p.every;
                        p.sleep.as_mut().reset(at);
                        return Poll::Ready(Some((p.make)()));
                    }
                    return Poll::Pending;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::Delta;
    use tokio_stream::StreamExt;

    #[tokio::test]
    async fn messages_that_render_nothing_do_not_hold_off_the_ping() {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        // Reasoning the client never sees: a message every 20 ms that renders to nothing.
        let feeder = tokio::spawn(async move {
            for _ in 0..50 {
                if tx.send(Msg::Delta(Delta::default())).is_err() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        });
        let mut s = MsgStream::new(None, rx, |_m: Msg| Rendered {
            items: Vec::<&'static str>::new(),
            end: false,
        })
        .with_ping(Duration::from_millis(100), || "ping");
        let first = tokio::time::timeout(Duration::from_millis(600), s.next()).await;
        feeder.abort();
        assert_eq!(first.ok().flatten(), Some("ping"));
    }
}
