"""Runs bench/llama_greedy.cpp under several llama.cpp configurations and records each one's greedy
token ids in the reference file's `llama_configs` (see docs/perf/2026-12-18-qwen4exp.md).

    python bench/llama_configs.py --exe <llama_greedy executable> --llama-bin <llama.cpp build/bin> \
        --model <first shard> [--config NAME ...] [--out-dir DIR] [--merge]

Each configuration is run in its own process, one after the other (the GPU holds one at a time);
its JSON goes to --out-dir. --merge (alone, or after the runs) writes every result found in
--out-dir into bench/data/qwen4_35b_reference.json under `llama_configs`, with the first index at
which each prompt's tokens differ from the frozen reference (`tasks[].greedy_tokens`, config C)
or null. The frozen reference itself is never changed.

    python bench/llama_configs.py --logits --exe ... --llama-bin ... --model ... --out-dir DIR

--logits instead measures how far the configurations' logits are from each other. Each of
LOGIT_CONFIGS runs along the frozen reference's tokens and dumps its logits to --out-dir (about
380 MB each). bench/data/qwen4_35b_logits.json gets the reference configuration's top tokens with
their logits at every position, and the distance between every two configurations. Dumps already in
--out-dir are not run again. Needs numpy.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "bench" / "data" / "qwen4_35b_reference.json"
LOGITS = ROOT / "bench" / "data" / "qwen4_35b_logits.json"
TOP = 20  # tokens compared at each position: the reference configuration's most likely ones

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

# Config C first: the one the others, and Torsion, are measured against. Each takes about 3 minutes,
# except ubatch1-fa1, which reads the prompts one token at a time and takes about 27.
LOGIT_CONFIGS = ["server-fa1", "server-fa0", "chunk512-fa1", "chunk512-fa0", "A-ncmoe35", "B-ncmoe40", "ubatch1-fa1"]


def run(args, name, logits=False):
    drv, omb, _ = CONFIGS[name]
    stem = f"{name}.logits" if logits else name
    out = Path(args.out_dir) / f"{stem}.json"
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([args.llama_bin] + ([args.dll_dir] if args.dll_dir else []) + [env.get("PATH", "")])
    env.pop("GGML_OP_OFFLOAD_MIN_BATCH", None)
    if omb is not None:
        env["GGML_OP_OFFLOAD_MIN_BATCH"] = omb
    cmd = [args.exe, "--model", args.model, "--reference", str(REFERENCE), "--out", str(out), "--ctx", str(args.ctx)] + drv
    if logits:
        cmd += ["--logits-out", str(Path(args.out_dir) / f"{stem}.bin")]
    print(f"[{name}] {' '.join(cmd)}", flush=True)
    with open(Path(args.out_dir) / f"{stem}.log", "w", encoding="utf-8") as log:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit(f"[{name}] failed with exit code {r.returncode}; see {stem}.log")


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


def record_logits(args):
    """Reduces the dumps of LOGIT_CONFIGS to LOGITS."""
    import numpy as np

    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    tasks = ref["tasks"]
    n = len(tasks[0]["greedy_tokens"])

    def load(name):
        meta = json.loads((Path(args.out_dir) / f"{name}.logits.json").read_text(encoding="utf-8"))
        if [t["name"] for t in meta["tasks"]] != [t["name"] for t in tasks] or not meta["args"]["teacher_forced"]:
            sys.exit(f"{name}.logits.json is not a teacher-forced run over every task")
        raw = np.memmap(Path(args.out_dir) / f"{name}.logits.bin", dtype="<f4", mode="r")
        return raw.reshape(len(tasks), n, meta["n_vocab"])

    base = load(LOGIT_CONFIGS[0])
    frozen = np.array([t["greedy_tokens"] for t in tasks])
    if not (base.argmax(-1) == frozen).all():
        sys.exit(f"{LOGIT_CONFIGS[0]} does not reproduce the frozen reference's tokens")
    top = np.argsort(-base, axis=-1, kind="stable")[..., :TOP]
    x = {name: load(name) for name in LOGIT_CONFIGS}
    at_top = {name: np.take_along_axis(v, top, -1).astype(np.float64) for name, v in x.items()}

    def distance(a, b):
        d = at_top[a] - at_top[b]
        d -= d.mean(-1, keepdims=True)
        return np.sqrt((d**2).mean(-1))

    argmax_equal, from_reference, between = {}, {}, {}
    for i, a in enumerate(LOGIT_CONFIGS):
        for b in LOGIT_CONFIGS[i + 1:]:
            between[f"{a} / {b}"] = round(float(distance(a, b).mean()), 4)
        if i > 0:
            per_task = distance(LOGIT_CONFIGS[0], a).mean(-1)
            from_reference[a] = {t["name"]: round(float(v), 4) for t, v in zip(tasks, per_task)}
            argmax_equal[a] = int((x[a].argmax(-1) == frozen).sum())
            print(f"{a:13} argmax {argmax_equal[a]}/{frozen.size}  "
                  + ", ".join(f"{k} {v:.3f}" for k, v in from_reference[a].items()))
    for pair, v in sorted(between.items(), key=lambda kv: -kv[1]):
        print(f"{v:.4f}  {pair}")
    out = {
        "llama_build": ref["llama_build"],
        "model": ref["model"]["id"],
        "reference_config": LOGIT_CONFIGS[0],
        "metric": f"at each position of the reference's tokens, the root mean square over the reference "
                  f"configuration's top {TOP} tokens of the logit difference less its mean; then the mean over positions",
        "distances": between,
        "from_reference_per_task": from_reference,
        "argmax_equal_to_reference": argmax_equal,
        "tasks": [{"name": t["name"], "top_ids": top[i].tolist(),
                   "top_logits": [[round(float(v), 4) for v in row] for row in at_top[LOGIT_CONFIGS[0]][i]]} for i, t in enumerate(tasks)],
    }
    LOGITS.write_text(json.dumps(out) + "\n", encoding="utf-8", newline="\n")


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
    ap.add_argument("--logits", action="store_true", help="measure logit distances between configurations instead")
    args = ap.parse_args()
    if args.logits:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        for name in LOGIT_CONFIGS:
            if not (Path(args.out_dir) / f"{name}.logits.json").is_file():
                if not (args.exe and args.llama_bin and args.model):
                    sys.exit(f"no dump for {name}: running it needs --exe, --llama-bin and --model")
                run(args, name, logits=True)
        record_logits(args)
        return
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
