//! A response stream rendered from the engine's [`Msg`]s: each message becomes zero or more items (SSE events) in
//! a front door's wire format. Dropping the stream drops the receiver, which is how the engine thread learns the
//! client left.

use std::collections::VecDeque;
use std::pin::Pin;
use std::task::{Context, Poll};

use tokio::sync::mpsc::UnboundedReceiver;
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
}

impl<T, F: FnMut(Msg) -> Rendered<T>> MsgStream<T, F> {
    /// Starts with `first`, a message the handler already took off `rx`.
    pub fn new(first: Msg, rx: UnboundedReceiver<Msg>, mut render: F) -> Self {
        let r = render(first);
        Self {
            rx,
            pending: r.items.into(),
            render,
            ended: r.end,
        }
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
                    this.pending.extend(r.items);
                    this.ended = r.end;
                }
                Poll::Ready(None) => return Poll::Ready(None),
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}
