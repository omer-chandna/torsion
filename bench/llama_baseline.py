"""llama.cpp baseline on the coding decode benchmark (bench/data/coding_prompts.json).

    python bench/llama_baseline.py --bin <llama.cpp build/bin> --model <gguf> [--ctx 32768] [--reps 2]
        [--path-add <dir>] [--server [--fresh-server]] [--auto-fit] [--chat-kwargs JSON] [--output out.json]
        [-- <extra llama args, e.g. --n-cpu-moe 20>]

Each of the six chat requests is rendered with the GGUF's own chat template (jinja2, generation prompt appended, the
template's default thinking mode unless --chat-kwargs says otherwise) and run through llama-completion as a raw
prompt (-no-cnv), greedy, exactly --n-gen generated tokens (--ignore-eos), all layers on the GPU (-ngl 99) unless
--auto-fit is given or the extra arguments say otherwise. (Single-turn chat mode with a system prompt crashes
llama.cpp 5d4c8ee on Windows, so the template is applied here instead.) The decode and prompt speeds are llama.cpp's
own timing lines. Per task the best of --reps runs is kept; the summary is the geometric mean of decode tok/s over
the six tasks, the same aggregate as the spec's speed criterion.

--server loads the model once in llama-server and sends each prompt to /completion (cache_prompt off, so every
run reads its whole prompt). That is the only way to measure llama.cpp's own speculative decoding (for example
`-- --spec-type draft-mtp`), which llama-completion does not have; decode tok/s is then generated tokens over
generation time, so accepted drafts count. llama-server keeps n-gram tables across requests (ngram-* types), so a
repeated prompt replays its earlier output; --fresh-server starts a new server for every run to measure each request
on its own, the way the coding benchmark is defined.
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
import urllib.request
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


def render(template: str, messages: list[dict], **kwargs) -> str:
    from jinja2 import nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):
        """Hugging Face's {% generation %} ... {% endgeneration %} (marks assistant text): rendered as its body."""

        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.Scope(body, lineno=lineno)

    def raise_exception(msg):
        raise ValueError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation])
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
    return env.from_string(template).render(messages=messages, tools=None, add_generation_prompt=True, **kwargs)


def run_task(exe: Path, model: str, prompt: str, args, extra: list[str], env) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8", newline="") as f:
        # llama.cpp drops one trailing newline from a prompt file, which would turn the template's final "\n\n" into
        # "\n" (another token); one extra newline restores it
        f.write(prompt + "\n" if prompt.endswith("\n") else prompt)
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


class LlamaServer:
    """llama-server on 127.0.0.1:port for the lifetime of the `with` block."""

    def __init__(self, exe: Path, args, extra: list[str], env, port: int = 8181):
        self.url = f"http://127.0.0.1:{port}"
        gpu = [] if args.auto_fit else ["-ngl", "99"]
        cmd = [str(exe), "-m", args.model, "-c", str(args.ctx), *gpu, "-fa", "on", "--host", "127.0.0.1",
               "--port", str(port), "-np", "1", *extra]
        self.log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False, encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
        deadline = time.time() + args.timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                sys.exit(f"llama-server exited ({self.proc.returncode}):\n{self.tail()}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return
            except OSError:
                pass
            time.sleep(1)
        self.close()
        sys.exit("llama-server did not become ready in time")

    def tail(self) -> str:
        self.log.flush()
        return Path(self.log.name).read_text(encoding="utf-8", errors="replace")[-3000:]

    def complete(self, prompt: str, args) -> dict:
        body = json.dumps({"prompt": prompt, "n_predict": args.n_gen, "temperature": 0, "ignore_eos": True,
                           "cache_prompt": False}).encode()
        req = urllib.request.Request(self.url + "/completion", body, {"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            out = json.loads(r.read())
        wall = time.perf_counter() - t0
        t = out["timings"]
        res = {"prompt_tokens": t["prompt_n"], "prompt_tps": t["prompt_n"] / t["prompt_ms"] * 1000,
               "decode_runs": t["predicted_n"], "decode_tps": t["predicted_n"] / t["predicted_ms"] * 1000,
               "wall_s": wall, "text": out.get("content", "")[-400:]}
        if "draft_n" in t:
            res["draft_n"], res["draft_accepted"] = t["draft_n"], t.get("draft_n_accepted", 0)
        return res

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()
        os.unlink(self.log.name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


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
    ap.add_argument("--server", action="store_true", help="load once in llama-server and use /completion")
    ap.add_argument("--fresh-server", action="store_true",
                    help="with --server: a new llama-server for every run, so no state (n-gram tables) carries over")
    ap.add_argument("--chat-kwargs", default="{}",
                    help='JSON passed to the chat template, e.g. {"enable_thinking": false}; default: template defaults')
    ap.add_argument("--label", default="")
    ap.add_argument("--output")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="after --: extra llama-completion / llama-server arguments")
    args = ap.parse_args()
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra

    suffix = ".exe" if os.name == "nt" else ""
    env = dict(os.environ)
    if args.path_add:
        env["PATH"] = os.pathsep.join(args.path_add + [env.get("PATH", "")])
    data = json.loads(PROMPTS.read_text(encoding="utf-8"))
    template = chat_template(args.model)
    chat_kwargs = json.loads(args.chat_kwargs)
    res = {"label": args.label, "model": args.model, "ctx": args.ctx, "n_gen": args.n_gen, "extra": extra,
           "auto_fit": args.auto_fit, "server": args.server, "fresh_server": args.fresh_server,
           "chat_kwargs": chat_kwargs, "tasks": {}}
    server_exe = Path(args.bin) / f"llama-server{suffix}"
    server = LlamaServer(server_exe, args, extra, env) if args.server and not args.fresh_server else None

    def fresh_run(prompt: str) -> dict:
        with LlamaServer(server_exe, args, extra, env) as s:
            return s.complete(prompt, args)

    try:
        for task in data["tasks"]:
            prompt = render(template, task["messages"], **chat_kwargs)
            if args.fresh_server:
                runs = [fresh_run(prompt) for _ in range(args.reps)]
            elif server:
                runs = [server.complete(prompt, args) for _ in range(args.reps)]
            else:
                exe = Path(args.bin) / f"llama-completion{suffix}"
                runs = [run_task(exe, args.model, prompt, args, extra, env) for _ in range(args.reps)]
            best = max(runs, key=lambda r: r["decode_tps"])
            row = {"prompt_tokens": best["prompt_tokens"], "decode_tps": [round(r["decode_tps"], 2) for r in runs],
                   "prompt_tps": round(best["prompt_tps"], 1), "wall_s": round(best["wall_s"], 1)}
            note = ""
            if "draft_n" in best:
                row["draft_n"], row["draft_accepted"] = best["draft_n"], best["draft_accepted"]
                note = f" | drafts {best['draft_accepted']}/{best['draft_n']} accepted"
            res["tasks"][task["name"]] = row
            print(f"{task['name']:12s} {best['prompt_tokens']:5d} tok | decode {best['decode_tps']:6.1f} tok/s | "
                  f"prompt {best['prompt_tps']:7.1f} tok/s | wall {best['wall_s']:5.1f} s{note}", flush=True)
    finally:
        if server:
            server.close()
    best = [max(t["decode_tps"]) for t in res["tasks"].values()]
    res["decode_tps_geomean"] = round(math.exp(sum(map(math.log, best)) / len(best)), 2)
    print(f"geometric mean decode: {res['decode_tps_geomean']:.1f} tok/s")
    if args.output:
        Path(args.output).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
