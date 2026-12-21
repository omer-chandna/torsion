"""Runs bench/llama_greedy.cpp under several llama.cpp configurations and records each one's greedy
token ids in the reference file's `llama_configs` (see docs/perf/2026-12-18-qwen4exp.md).

    python bench/llama_configs.py --exe <llama_greedy executable> --llama-bin <llama.cpp build/bin> \
        --model <first shard> [--config NAME ...] [--out-dir DIR] [--merge]

Each configuration is run in its own process, one after the other (the GPU holds one at a time);
its JSON goes to --out-dir. --merge (alone, or after the runs) writes every result found in
--out-dir into bench/data/qwen4_35b_reference.json under `llama_configs`, with the first index at
which each prompt's tokens differ from the frozen reference (`tasks[].greedy_tokens`, config C)
or null. The frozen reference itself is never changed.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "bench" / "data" / "qwen4_35b_reference.json"

# name -> (driver arguments, GGML_OP_OFFLOAD_MIN_BATCH or None, description)
CONFIGS = {
    "server-fa1": (
        ["--split", "server", "--fa", "on", "--n-cpu-moe", "40"],
        "1",
        "llama-server's prompt batches (2048, ending 516 and 4 before the end; ubatch 512), flash "
        "attention, experts of every layer in host memory and multiplied on the GPU: config C",
    ),
    "server-fa0": (
        ["--split", "server", "--fa", "off", "--n-cpu-moe", "40"],
        "1",
        "as server-fa1 without flash attention",
    ),
    "chunk512-fa1": (
        ["--split", "chunk", "--batch", "512", "--ubatch", "512", "--fa", "on", "--n-cpu-moe", "40"],
        "1",
        "plain 512-token prompt batches, flash attention, GPU expert products",
    ),
    "chunk512-fa0": (
        ["--split", "chunk", "--batch", "512", "--ubatch", "512", "--fa", "off", "--n-cpu-moe", "40"],
        "1",
        "plain 512-token prompt batches, no flash attention, GPU expert products",
    ),
    "ubatch1-fa1": (
        ["--split", "chunk", "--batch", "512", "--ubatch", "1", "--fa", "on", "--n-cpu-moe", "40"],
        "1",
        "every prompt token in its own ubatch, so the prompt takes the decode arithmetic (MMVQ with "
        "q8_1 activations, f32 activations into the BF16 products), as Torsion computes every column",
    ),
    "A-ncmoe35": (
        ["--split", "server", "--fa", "on", "--n-cpu-moe", "35"],
        None,
        "config A (--n-cpu-moe 35): decode multiplies the experts of layers 0-34 on the CPU",
    ),
    "B-ncmoe40": (
        ["--split", "server", "--fa", "on", "--n-cpu-moe", "40"],
        None,
        "config B (--n-cpu-moe 40): decode multiplies every layer's experts on the CPU",
    ),
}


def run(args, name):
    drv, omb, _ = CONFIGS[name]
    out = Path(args.out_dir) / f"{name}.json"
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([args.llama_bin] + ([args.dll_dir] if args.dll_dir else []) + [env.get("PATH", "")])
    env.pop("GGML_OP_OFFLOAD_MIN_BATCH", None)
    if omb is not None:
        env["GGML_OP_OFFLOAD_MIN_BATCH"] = omb
    cmd = [args.exe, "--model", args.model, "--reference", str(REFERENCE), "--out", str(out), "--ctx", str(args.ctx)] + drv
    print(f"[{name}] {' '.join(cmd)}", flush=True)
    with open(Path(args.out_dir) / f"{name}.log", "w", encoding="utf-8") as log:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit(f"[{name}] failed with exit code {r.returncode}; see {name}.log")


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def merge(args):
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    frozen = {t["name"]: t["greedy_tokens"] for t in ref["tasks"]}
    configs = ref.get("llama_configs", {})
    for name in CONFIGS:
        p = Path(args.out_dir) / f"{name}.json"
        if not p.is_file():
            continue
        res = json.loads(p.read_text(encoding="utf-8"))
        drv, omb, desc = CONFIGS[name]
        toks = {t["name"]: t["greedy_tokens"] for t in res["tasks"]}
        if set(toks) != set(frozen):
            sys.exit(f"{p}: has tasks {sorted(toks)}, expected all of {sorted(frozen)}")
        configs[name] = {
            "description": desc,
            "driver": "bench/llama_greedy.cpp " + " ".join(drv + ["--ctx", str(res["args"]["ctx"])]),
            "env": {"GGML_OP_OFFLOAD_MIN_BATCH": omb} if omb is not None else {},
            "gpu_experts": omb is not None,
            "debug": False,
            "greedy_tokens": toks,
            "first_diff_vs_reference": {n: first_diff(toks[n], frozen[n]) for n in frozen},
        }
        print(f"merged {name}: " + ", ".join(f"{n} {configs[name]['first_diff_vs_reference'][n]}" for n in frozen))
    ref["llama_configs"] = configs
    REFERENCE.write_text(json.dumps(ref) + "\n", encoding="utf-8", newline="\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", help="the built llama_greedy executable")
    ap.add_argument("--llama-bin", help="llama.cpp's build/bin (its DLLs go on PATH)")
    ap.add_argument("--dll-dir", help="on Windows, the CUDA runtime DLLs llama.cpp was built against")
    ap.add_argument("--model", help="first shard of the Qwen4 35B-A3B UD-Q4_K_M GGUF")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--config", action="append", choices=sorted(CONFIGS), help="default: all")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--merge", action="store_true", help="record the results in the reference file")
    args = ap.parse_args()
    names = args.config or ([] if args.merge and not args.exe else list(CONFIGS))
    if names and not (args.exe and args.llama_bin and args.model):
        sys.exit("running configurations needs --exe, --llama-bin and --model")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for name in names:
        run(args, name)
    if args.merge:
        merge(args)


if __name__ == "__main__":
    main()
