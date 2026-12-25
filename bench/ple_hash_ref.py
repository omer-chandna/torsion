#!/usr/bin/env python3
"""Independent Python port of the qwen4exp PLE n-gram row hash (facts §3.6).

Computes the 16 per-layer embedding table row indices for each token of a sequence:
- cut window on ple.eos_token_id (248044, <|endoftext|>); a token's own EOS does not cut
  its own context, while any earlier EOS or missing predecessor before rank 0 fills the
  remaining slots with ple.eos_token_id;
- wrapping 64-bit multiply and XOR for n = 2 (bigram, heads 0..7) and n = 3 (trigram,
  heads 8..15);
- row[h] = (mixed % head_vocab_sizes[h]) + head_offsets[h].

Can be imported (`ple_rows`, `ple_rows_seq`) or invoked as a CLI reading a JSON object
`{"sequences": [[...], ...]}` from stdin and writing `{"rows": [[[...16...], ...], ...]}`
to stdout.
"""

from __future__ import annotations

import json
import sys
from typing import Sequence

MASK64 = (1 << 64) - 1

# Exact Qwen4 35B-A3B metadata constants (facts §1, verified from GGUF headers).
DEFAULT_EOS_TOKEN_ID = 248044
DEFAULT_MULTIPLIERS = (23703573157769, 20109073645365, 8052911324071)
DEFAULT_HEAD_OFFSETS = (
    0,
    10000019,
    20000098,
    30000201,
    40000322,
    50000461,
    60000602,
    70000771,
    80000960,
    90001183,
    100001412,
    110001659,
    120001912,
    130002173,
    140002444,
    150002747,
)
DEFAULT_HEAD_VOCAB_SIZES = (
    10000019,
    10000079,
    10000103,
    10000121,
    10000139,
    10000141,
    10000169,
    10000189,
    10000223,
    10000229,
    10000247,
    10000253,
    10000261,
    10000271,
    10000303,
    10000339,
)


def ple_rows(
    tokens: Sequence[int],
    rank: int,
    *,
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
    multipliers: Sequence[int] = DEFAULT_MULTIPLIERS,
    head_offsets: Sequence[int] = DEFAULT_HEAD_OFFSETS,
    head_vocab_sizes: Sequence[int] = DEFAULT_HEAD_VOCAB_SIZES,
) -> list[int]:
    """Return the 16 table row indices for `tokens[rank]`."""
    if not (0 <= rank < len(tokens)):
        raise ValueError(f"rank {rank} out of range for sequence of length {len(tokens)}")
    ctx = [tokens[rank], eos_token_id, eos_token_id]
    cut = False
    for s in (1, 2):
        t = None if (cut or rank < s) else tokens[rank - s]
        if t is None or t < 0 or t == eos_token_id:
            cut = True
        ctx[s] = eos_token_id if cut else t

    rows: list[int] = []
    for n in (2, 3):
        mixed = ((ctx[0] & MASK64) * multipliers[0]) & MASK64
        for j in range(1, n):
            mixed ^= ((ctx[j] & MASK64) * multipliers[j]) & MASK64
        base = (n - 2) * 8
        for g in range(8):
            h = base + g
            rows.append((mixed % head_vocab_sizes[h]) + head_offsets[h])
    return rows


def ple_rows_seq(tokens: Sequence[int], **kwargs) -> list[list[int]]:
    return [ple_rows(tokens, r, **kwargs) for r in range(len(tokens))]


def main() -> int:
    req = json.load(sys.stdin)
    kwargs = {}
    if "eos_token_id" in req:
        kwargs["eos_token_id"] = req["eos_token_id"]
    if "multipliers" in req:
        kwargs["multipliers"] = req["multipliers"]
    if "head_offsets" in req:
        kwargs["head_offsets"] = req["head_offsets"]
    if "head_vocab_sizes" in req:
        kwargs["head_vocab_sizes"] = req["head_vocab_sizes"]
    out = {"rows": [ple_rows_seq(seq, **kwargs) for seq in req["sequences"]]}
    json.dump(out, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
