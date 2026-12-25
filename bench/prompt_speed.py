"""Prompt-reading speed: Torsion's qwen35 prefill against llama.cpp's llama-bench, interleaved.

    python bench/prompt_speed.py --model <gguf> --llama-bin <llama.cpp build/bin> [--path-add <dir>]
        [--rounds 3] [--reps 5] [--exe <prompt_timing>] [--output out.json]

Build the Torsion side first: `cargo build --release --features cuda -p torsion-sys --example prompt_timing`.

Each round runs `prompt_timing` (fresh prefill of the six reference prompts, minimum of --reps runs; restored
remainders of 1, 7 and 70 tokens of the "refactor" prompt) and `llama-bench -p <the six prompt lengths> -n 0 -fa 1
-ngl 99 -r <reps> -o json`, one after the other and never at the same time. The order alternates from round to round,
so a slow drift of the machine (clocks, background load) lands on both sides alike. The table has, per prompt, the
median over the rounds of tok/s for both and their ratio, then the geometric means, then Torsion's restored TTFTs
(median over rounds, ms). The script measures and always exits 0; the perf log records the result.

--path-add puts a folder on PATH (llama.cpp's CUDA runtime DLLs).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "bench" / "data" / "qwen38_9b_reference.json"


def die(msg: str) -> None:
    sys.exit(f"error: {msg}")


def geomean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def run(cmd: list[str], env: dict) -> str:
    p = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if p.returncode != 0:
        die(f"{cmd[0]} failed ({p.returncode}):\n{p.stdout[-1500:]}\n{p.stderr[-2500:]}")
    return p.stdout


def run_torsion(exe: Path, reps: int, env: dict) -> dict:
    res = json.loads(run([str(exe), "--reps", str(reps)], env))
    return {
        "fresh": {t["tokens"]: t["tokens"] * 1000.0 / t["ms"] for t in res["fresh"]},
        "restored": {r["left"]: r["ms"] for r in res["restored"]},
    }


def run_llama(exe: Path, model: str, lengths: list[int], reps: int, env: dict) -> dict:
    cmd = [str(exe), "-m", model, "-p", ",".join(map(str, lengths)), "-n", "0", "-r", str(reps), "-fa", "1",
           "-ngl", "99", "-o", "json"]
    out = run(cmd, env)
    rows = json.loads(out[out.index("["):])
    tps = {int(r["n_prompt"]): float(r["avg_ts"]) for r in rows if int(r["n_prompt"]) > 0}
    missing = [n for n in lengths if n not in tps]
    if missing:
        die(f"llama-bench gave no result for prompt lengths {missing}")
    return tps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="GGUF path (the file the frozen reference is for)")
    ap.add_argument("--llama-bin", required=True, help="llama.cpp build/bin folder")
    ap.add_argument("--path-add", action="append", default=[], help="folder prepended to PATH (CUDA runtime DLLs)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=5, help="repetitions inside each run, for both sides")
    ap.add_argument("--exe", help="the prompt_timing example (default: target/release/examples/prompt_timing)")
    ap.add_argument("--output", help="write the raw per-round results and the table's numbers as JSON")
    args = ap.parse_args()

    exe = Path(args.exe) if args.exe else ROOT / "target" / "release" / "examples" / "prompt_timing"
    if not exe.exists() and exe.with_suffix(".exe").exists():
        exe = exe.with_suffix(".exe")
    if not exe.exists():
        die(f"{exe} not found; build it: cargo build --release --features cuda -p torsion-sys --example prompt_timing")
    bench = Path(args.llama_bin) / "llama-bench"
    if not bench.exists() and bench.with_suffix(".exe").exists():
        bench = bench.with_suffix(".exe")
    if not bench.exists():
        die(f"llama-bench not found in {args.llama_bin}")
    env = dict(os.environ)
    env["TORSION_QWEN35_GGUF"] = args.model
    if args.path_add:
        env["PATH"] = os.pathsep.join(args.path_add + [env.get("PATH", "")])

    tasks = json.loads(REFERENCE.read_text(encoding="utf-8"))["tasks"]
    lengths = [len(t["prompt_ids"]) for t in tasks]
    if len(set(lengths)) != len(lengths):
        # prompt_timing and llama-bench results are matched by prompt length, so equal lengths would merge tasks
        die("two reference prompts have the same length; the results are keyed by length")
    names = dict(zip(lengths, (t["name"] for t in tasks)))

    rounds = []
    for r in range(args.rounds):
        order = ["torsion", "llama"] if r % 2 == 0 else ["llama", "torsion"]
        res = {}
        for side in order:
            print(f"round {r + 1}/{args.rounds}: {side}", file=sys.stderr, flush=True)
            if side == "torsion":
                res[side] = run_torsion(exe, args.reps, env)
            else:
                res[side] = run_llama(bench, args.model, lengths, args.reps, env)
        rounds.append(res)

    med_t = {n: statistics.median(r["torsion"]["fresh"][n] for r in rounds) for n in lengths}
    med_l = {n: statistics.median(r["llama"][n] for r in rounds) for n in lengths}
    ratios = {n: med_t[n] / med_l[n] for n in lengths}
    left = sorted(rounds[0]["torsion"]["restored"])
    med_r = {k: statistics.median(r["torsion"]["restored"][k] for r in rounds) for k in left}

    print(f"Prompt tok/s, median of {args.rounds} rounds (llama-bench -fa 1 -ngl 99):\n")
    print("| Task (prompt tokens) | llama.cpp | Torsion | Ratio |")
    print("|---|---:|---:|---:|")
    for n in lengths:
        print(f"| {names[n]} ({n}) | {med_l[n]:.1f} | {med_t[n]:.1f} | {ratios[n]:.3f} |")
    gl, gt = geomean(list(med_l.values())), geomean(list(med_t.values()))
    print(f"| **geometric mean** | {gl:.1f} | {gt:.1f} | {gt / gl:.3f} |")
    print("\nTorsion restored-prefix TTFT of the \"refactor\" prompt, ms (median of rounds):\n")
    print("| Tokens left | " + " | ".join(str(k) for k in left) + " |")
    print("|---|" + "---:|" * len(left))
    print("| ms | " + " | ".join(f"{med_r[k]:.1f}" for k in left) + " |")

    if args.output:
        Path(args.output).write_text(json.dumps({
            "rounds": rounds,
            "median": {"torsion": med_t, "llama": med_l, "ratio": ratios, "restored_ms": med_r},
            "geomean": {"torsion": gt, "llama": gl, "ratio": gt / gl},
        }, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
