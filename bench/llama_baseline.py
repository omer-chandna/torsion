"""llama.cpp baseline on the coding decode benchmark (bench/data/coding_prompts.json).

    python bench/llama_baseline.py --bin <llama.cpp build/bin> --model <gguf> [--ctx 32768] [--reps 2]
        [--path-add <dir>] [--output out.json] [-- <extra llama-completion args, e.g. --n-cpu-moe 20>]

Each of the six chat requests is rendered with the GGUF's own chat template (jinja2, the template's default thinking
mode, generation prompt appended) and run through llama-completion as a raw prompt (-no-cnv), greedy, exactly --n-gen
generated tokens (--ignore-eos), all layers on the GPU (-ngl 99) unless --auto-fit is given or the extra arguments say otherwise. (Single-turn chat
mode with a system prompt crashes llama.cpp 5d4c8ee on Windows, so the template is applied here instead.) The decode and prompt speeds are llama.cpp's own
timing lines. Per task the best of --reps runs is kept; the summary is the geometric mean of decode tok/s over the
six tasks, the same aggregate as the spec's speed criterion.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPTS = ROOT / "data" / "coding_prompts.json"

# common_perf_print: prompt eval time =   57.24 ms /    14 tokens (  4.09 ms per token,   244.60 tokens per second)
# common_perf_print:        eval time =  273.04 ms /    12 runs   ( 22.75 ms per token,    43.95 tokens per second)
PERF = re.compile(r"_perf_[a-z_]*print:\s+(prompt eval|eval) time =\s+([\d.]+) ms /\s+(\d+) (?:tokens|runs)")

# GGUF metadata value types: scalar sizes by type id; 8 = string, 9 = array
_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def chat_template(path: str) -> str:
    """tokenizer.chat_template from a GGUF file's metadata (first shard of a split file)."""
    with open(path, "rb") as f:
        def u(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def string() -> bytes:
            return f.read(u("Q"))

        def skip(t: int) -> None:
            if t == 8:
                f.seek(u("Q"), 1)
            elif t == 9:
                et, n = u("I"), u("Q")
                if et in _SCALAR:
                    f.seek(_SCALAR[et] * n, 1)
                else:
                    for _ in range(n):
                        skip(et)
            else:
                f.seek(_SCALAR[t], 1)

        if f.read(4) != b"GGUF":
            sys.exit(f"{path}: not a GGUF file")
        u("I")
        u("Q")
        for _ in range(u("Q")):
            key, t = string().decode("utf-8"), u("I")
            if key == "tokenizer.chat_template" and t == 8:
                return string().decode("utf-8")
            skip(t)
    sys.exit(f"{path}: no tokenizer.chat_template")


def render(template: str, messages: list[dict]) -> str:
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise ValueError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
    return env.from_string(template).render(messages=messages, tools=None, add_generation_prompt=True)


def run_task(exe: Path, model: str, prompt: str, args, extra: list[str], env) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8", newline="") as f:
        f.write(prompt)
        prompt_file = f.name
    gpu = [] if args.auto_fit else ["-ngl", "99"]  # without -ngl, llama.cpp fits layers / experts to free VRAM
    cmd = [str(exe), "-m", model, "-c", str(args.ctx), *gpu, "-fa", "on", "-no-cnv", "-f", prompt_file,
           "-n", str(args.n_gen), "--temp", "0", "--ignore-eos", "--no-display-prompt", *extra]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                           stdin=subprocess.DEVNULL, timeout=args.timeout)
    finally:
        os.unlink(prompt_file)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        sys.exit(f"llama-completion failed ({p.returncode}):\n{p.stderr[-3000:]}")
    found = {kind: (float(ms), int(n)) for kind, ms, n in PERF.findall(p.stderr)}
    if "eval" not in found or "prompt eval" not in found:
        sys.exit(f"no timing lines in llama-completion output:\n{p.stderr[-3000:]}")
    (pms, pn), (dms, dn) = found["prompt eval"], found["eval"]
    return {"prompt_tokens": pn, "prompt_tps": pn / pms * 1000, "decode_runs": dn, "decode_tps": dn / dms * 1000,
            "wall_s": wall, "text": p.stdout[-400:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="llama.cpp build/bin folder")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--n-gen", type=int, default=256)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--path-add", action="append", default=[], help="folder prepended to PATH (CUDA runtime DLLs)")
    ap.add_argument("--auto-fit", action="store_true", help="omit -ngl 99 and let llama.cpp --fit place the model")
    ap.add_argument("--label", default="")
    ap.add_argument("--output")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="after --: extra llama-completion arguments")
    args = ap.parse_args()
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra

    exe = Path(args.bin) / ("llama-completion.exe" if os.name == "nt" else "llama-completion")
    env = dict(os.environ)
    if args.path_add:
        env["PATH"] = os.pathsep.join(args.path_add + [env.get("PATH", "")])
    data = json.loads(PROMPTS.read_text(encoding="utf-8"))
    template = chat_template(args.model)
    res = {"label": args.label, "model": args.model, "ctx": args.ctx, "n_gen": args.n_gen, "extra": extra,
           "auto_fit": args.auto_fit,
           "tasks": {}}
    for task in data["tasks"]:
        prompt = render(template, task["messages"])
        runs = [run_task(exe, args.model, prompt, args, extra, env) for _ in range(args.reps)]
        best = max(runs, key=lambda r: r["decode_tps"])
        res["tasks"][task["name"]] = {"prompt_tokens": best["prompt_tokens"],
                                      "decode_tps": [round(r["decode_tps"], 2) for r in runs],
                                      "prompt_tps": round(best["prompt_tps"], 1), "wall_s": round(best["wall_s"], 1)}
        print(f"{task['name']:12s} {best['prompt_tokens']:5d} tok | decode {best['decode_tps']:6.1f} tok/s | "
              f"prompt {best['prompt_tps']:7.1f} tok/s | wall {best['wall_s']:5.1f} s", flush=True)
    best = [max(t["decode_tps"]) for t in res["tasks"].values()]
    res["decode_tps_geomean"] = round(math.exp(sum(map(math.log, best)) / len(best)), 2)
    print(f"geometric mean decode: {res['decode_tps_geomean']:.1f} tok/s")
    if args.output:
        Path(args.output).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
