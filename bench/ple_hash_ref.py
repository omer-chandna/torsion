#!/usr/bin/env python3
"""Independent Python port of qwen4exp PLE n-gram row selection (facts §3.6).

Computes the 16 n-gram table row indices for each token position of a sequence,
matching llama.cpp qwen4exp.cpp:1404-1503:
  - bigram heads 0..7 (n = 2) and trigram heads 8..15 (n = 3)
  - wrapping 64-bit unsigned multiply + xor with ple.layer_multipliers
  - window cut on NULL (before sequence start) or ple.eos_token_id (248044);
    the token's own c0 never cuts.

Can be imported as a library (`ple_rows(...)`) or run as a CLI check dumping
JSON test vectors for the C++ reference / engine tests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

MASK64 = (1 << 64) - 1

# Frozen Qwen4-35B-A3B GGUF metadata values (facts §1).
# Note: head_vocab_sizes are 16 primes and head_offsets are their prefix sums;
# callers with a real GGUF header can pass exact metadata arrays instead.
DEFAULT_EOS_TOKEN_ID = 248044
DEFAULT_LAYER_MULTIPLIERS = (23703573157769, 20109073645365, 8052911324071)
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


def _prefix_sums(sizes: Sequence[int]) -> tuple[int, ...]:
    out: list[int] = []
    acc = 0
    for s in sizes:
        out.append(acc)
        acc += s
    return tuple(out)


DEFAULT_HEAD_OFFSETS = _prefix_sums(DEFAULT_HEAD_VOCAB_SIZES)


def ple_rows(
    tokens: Sequence[int],
    rank: int,
    *,
    multipliers: Sequence[int] = DEFAULT_LAYER_MULTIPLIERS,
    head_offsets: Sequence[int] = DEFAULT_HEAD_OFFSETS,
    head_vocab_sizes: Sequence[int] = DEFAULT_HEAD_VOCAB_SIZES,
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
) -> list[int]:
    """Return the 16 n-gram table row indices for `tokens[rank]`."""
    if not (0 <= rank < len(tokens)):
        raise IndexError(f"rank {rank} out of range for sequence length {len(tokens)}")
    if len(multipliers) != 3 or len(head_offsets) != 16 or len(head_vocab_sizes) != 16:
        raise ValueError("expected 3 multipliers, 16 head_offsets, 16 head_vocab_sizes")

    ctx = [0, 0, 0]
    ctx[0] = int(tokens[rank])
    cut = False
    for s in (1, 2):
        if cut or rank < s:
            t = None
        else:
            t = int(tokens[rank - s])
        cut = cut or (t is None) or (t == eos_token_id)
        ctx[s] = eos_token_id if cut else int(t)

    rows: list[int] = []
    for n in (2, 3):
        mixed = 0
        for i in range(n):
            term = ((ctx[i] & MASK64) * (multipliers[i] & MASK64)) & MASK64
            mixed ^= term
        for g in range(8):
            h = (n - 2) * 8 + g
            rows.append(int((mixed % head_vocab_sizes[h]) + head_offsets[h]))
    return rows


def synthetic_cases(eos: int = DEFAULT_EOS_TOKEN_ID) -> list[tuple[str, list[int]]]:
    """Edge cases covering 248044 at ranks 0, 1, 2, consecutive EOS, and mid-sequence."""
    return [
        ("eos_rank0", [eos, 42, 99, 1001, 248046, 7]),
        ("eos_rank1", [17, eos, 99, 1001, 248046, 7]),
        ("eos_rank2", [17, 42, eos, 1001, 248046, 7]),
        ("eos_double_mid", [10, 20, 30, eos, eos, 40, 50, 60]),
        ("im_end_does_not_cut", [248045, 248046, 198, 248045, 248068]),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute qwen4exp PLE n-gram row indices")
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "qwen4_35b_reference.json",
        help="Path to bench/data/qwen4_35b_reference.json",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=300,
        help="Max tokens per reference prompt to hash (default 300)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full JSON test cases to stdout (for cross-checking C++/Rust)",
    )
    args = parser.parse_args()

    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    cases: list[dict[str, object]] = []
    for task in ref["tasks"]:
        toks = [int(t) for t in task["prompt_tokens"][: args.limit]]
        rows = [ple_rows(toks, r) for r in range(len(toks))]
        cases.append({"name": task["name"], "tokens": toks, "rows": rows})
    for name, toks in synthetic_cases():
        rows = [ple_rows(toks, r) for r in range(len(toks))]
        cases.append({"name": name, "tokens": toks, "rows": rows})

    if args.json:
        print(
            json.dumps(
                {
                    "eos_token_id": DEFAULT_EOS_TOKEN_ID,
                    "multipliers": list(DEFAULT_LAYER_MULTIPLIERS),
                    "head_offsets": list(DEFAULT_HEAD_OFFSETS),
                    "head_vocab_sizes": list(DEFAULT_HEAD_VOCAB_SIZES),
                    "cases": cases,
                }
            )
        )
    else:
        for c in cases:
            toks = c["tokens"]
            rows = c["rows"]
            print(f"{c['name']}: {len(toks)} tokens, rank0={rows[0][:4]}..., last={rows[-1][:4]}...")


if __name__ == "__main__":
    main()
