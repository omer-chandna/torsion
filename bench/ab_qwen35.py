"""Interleaved A/B: qwen-coder-kernel's decode_bench against `torsion bench` on the same model.

    python bench/ab_qwen35.py --model <gguf path or torsion model name> --qck-dir <qwen-coder-kernel checkout>
        [--torsion <torsion binary>] [--python <python of qwen-coder-kernel>] [--rounds 3] [--reps 2]
        [--out-dir <folder for the raw JSON of every run>] [--reference bench/data/qwen38_9b_reference.json]

Each round runs qwen-coder-kernel (`python -m benchmarks.decode_bench --ctx 32768`) and then `torsion bench`, one after
the other and never at the same time; the order alternates from round to round, so a slow drift of the machine
(clocks, background load) lands on both sides alike. Per task the best of --reps runs counts inside each run, the
median over the rounds is reported, and the geometric mean of those medians is the aggregate (the spec's speed
criterion).

The gate: the geometric mean of torsion's medians is at least 0.97 of qwen-coder-kernel's, and the 256 greedy tokens
of every task are equal in every run, torsion's to the frozen reference's `greedy_tokens` and qwen-coder-kernel's to
the reference's `qck_greedy_tokens` (or `greedy_tokens` where a task has none). A task where the two differ is one
whose reference was re-frozen from Torsion after a deliberate change of arithmetic (see the reference's `revisions`);
whether torsion's tokens equal qwen-coder-kernel's is reported for every task. Exit status 0 if both hold, 1 otherwise.

Both sides must load the same GGUF: qwen-coder-kernel loads the file it is configured with (its DEFAULT_MODEL), so
point --model at that file or at the same model by name.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE = 0.97


def die(msg: str) -> None:
    sys.exit(f"error: {msg}")


def geomean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def run_qck(python: str, qck_dir: Path, ctx: int, reps: int, out: Path, env: dict) -> dict:
    cmd = [python, "-m", "benchmarks.decode_bench", "--ctx", str(ctx), "--reps", str(reps), "--output", str(out)]
    p = subprocess.run(cmd, cwd=qck_dir, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        die(f"qwen-coder-kernel decode_bench failed ({p.returncode}):\n{p.stdout[-1500:]}\n{p.stderr[-2500:]}")
    res = json.loads(out.read_text(encoding="utf-8"))
    return {name: {"tps": max(t["decode_tps"]), "tokens": t["tokens"]} for name, t in res["tasks"].items()}


def run_torsion(exe: Path, model: str, reps: int, out: Path, env: dict) -> dict:
    cmd = [str(exe), "bench", model, "--reps", str(reps), "--output", str(out)]
    p = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if p.returncode != 0:
        die(f"torsion bench failed ({p.returncode}):\n{p.stdout[-1500:]}\n{p.stderr[-2500:]}")
    res = json.loads(out.read_text(encoding="utf-8"))
    tasks = res["tasks"]
    if isinstance(tasks, dict):
        tasks = [{"name": k, **v} for k, v in tasks.items()]
    return {t["name"]: {"tps": t["decode_tps"], "tokens": t["tokens"]} for t in tasks}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="GGUF path or a name from `torsion models` (for torsion bench)")
    ap.add_argument("--qck-dir", default=os.environ.get("QCK_DIR"),
                    help="qwen-coder-kernel checkout, built (default: $QCK_DIR)")
    ap.add_argument("--torsion", default=None, help="torsion binary (default: target/release/torsion)")
    ap.add_argument("--python", default=sys.executable, help="python that runs qwen-coder-kernel")
    ap.add_argument("--rounds", type=int, default=3, help="interleaved rounds, at least 3 (default 3)")
    ap.add_argument("--reps", type=int, default=2, help="runs per task inside one bench run; the best counts")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--reference", default=str(ROOT / "bench" / "data" / "qwen38_9b_reference.json"))
    ap.add_argument("--out-dir", default=None, help="keep the raw JSON of every run here (default: a temp folder)")
    ap.add_argument("--output", default=None, help="write the summary as JSON")
    args = ap.parse_args()
    if args.rounds < 3:
        # A median of one or two rounds is one run or a mean, which a single slow run moves.
        ap.error(f"--rounds must be at least 3, not {args.rounds}: each task's speed is the median over the rounds")

    if not args.qck_dir:
        die("give --qck-dir or set QCK_DIR to the qwen-coder-kernel checkout")
    qck_dir = Path(args.qck_dir)
    if not (qck_dir / "benchmarks" / "decode_bench.py").is_file():
        die(f"{qck_dir} has no benchmarks/decode_bench.py")
    exe = Path(args.torsion) if args.torsion else ROOT / "target" / "release" / ("torsion.exe" if os.name == "nt" else "torsion")
    if not exe.is_file():
        die(f"{exe} not found; build it with `cargo build --release --features cuda` or pass --torsion")
    ref_path = Path(args.reference)
    if not ref_path.is_file():
        die(f"reference {ref_path} not found")
    ref_tasks = json.loads(ref_path.read_text(encoding="utf-8"))["tasks"]
    reference = {t["name"]: t["greedy_tokens"] for t in ref_tasks}
    qck_reference = {t["name"]: t.get("qck_greedy_tokens", t["greedy_tokens"]) for t in ref_tasks}
    out_dir = Path(args.out_dir).resolve() if args.out_dir else Path(tempfile.mkdtemp(prefix="ab_qwen35_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)

    qck_runs: list[dict] = []
    tor_runs: list[dict] = []
    for r in range(args.rounds):
        order = ["qck", "torsion"] if r % 2 == 0 else ["torsion", "qck"]
        for side in order:
            t0 = time.time()
            if side == "qck":
                qck_runs.append(run_qck(args.python, qck_dir, args.ctx, args.reps, out_dir / f"qck_{r}.json", env))
            else:
                tor_runs.append(run_torsion(exe, args.model, args.reps, out_dir / f"torsion_{r}.json", env))
            runs = qck_runs if side == "qck" else tor_runs
            g = geomean([t["tps"] for t in runs[-1].values()])
            print(f"round {r + 1}/{args.rounds} {side:8s} geomean {g:7.1f} tok/s ({time.time() - t0:.0f} s)", flush=True)

    names = list(reference)
    for runs, who in ((qck_runs, "qwen-coder-kernel"), (tor_runs, "torsion")):
        for run in runs:
            if sorted(run) != sorted(names):
                die(f"{who} reported tasks {sorted(run)}, expected {sorted(names)}")

    rows = []
    all_equal = True
    for n in names:
        q = statistics.median(run[n]["tps"] for run in qck_runs)
        t = statistics.median(run[n]["tps"] for run in tor_runs)
        vs_qck = all(run[n]["tokens"] == qrun[n]["tokens"] for run in tor_runs for qrun in qck_runs)
        vs_ref = all(run[n]["tokens"] == reference[n] for run in tor_runs)
        qck_ref = all(run[n]["tokens"] == qck_reference[n] for run in qck_runs)
        equal = vs_ref and qck_ref
        all_equal &= equal
        rows.append({"task": n, "qck": q, "torsion": t, "ratio": t / q, "tokens_equal_qck": vs_qck,
                     "tokens_equal_reference": vs_ref, "qck_equals_reference": qck_ref,
                     "qck_all": [run[n]["tps"] for run in qck_runs], "torsion_all": [run[n]["tps"] for run in tor_runs]})
    gq = geomean([r["qck"] for r in rows])
    gt = geomean([r["torsion"] for r in rows])
    ratio = gt / gq

    print(f"\n{'task':14s} {'qck':>8s} {'torsion':>8s} {'ratio':>7s}  "
          "tokens equal (torsion vs qck / torsion vs reference / qck vs its reference)")
    for r in rows:
        print(f"{r['task']:14s} {r['qck']:8.1f} {r['torsion']:8.1f} {r['ratio']:7.3f}  "
              f"{'yes' if r['tokens_equal_qck'] else 'no'} / {'yes' if r['tokens_equal_reference'] else 'NO'} / "
              f"{'yes' if r['qck_equals_reference'] else 'NO'}")
    print(f"{'geomean':14s} {gq:8.1f} {gt:8.1f} {ratio:7.3f}")
    ok_speed = ratio >= GATE
    print(f"\nspeed gate (ratio >= {GATE}): {'PASS' if ok_speed else 'FAIL'}   "
          f"tokens equal their references on every task: {'PASS' if all_equal else 'FAIL'}")
    print(f"raw results: {out_dir}")
    if args.output:
        Path(args.output).write_text(json.dumps({"rounds": args.rounds, "reps": args.reps, "tasks": rows,
                                                 "geomean_qck": gq, "geomean_torsion": gt, "ratio": ratio,
                                                 "speed_gate": ok_speed, "tokens_equal": all_equal}, indent=1) + "\n",
                                     encoding="utf-8")
    sys.exit(0 if ok_speed and all_equal else 1)


if __name__ == "__main__":
    main()
