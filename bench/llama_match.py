"""Does Torsion's greedy output agree with llama.cpp's (the reference implementation) on the coding prompts?

    python bench/llama_match.py --model <gguf path> [--llama-bin <llama.cpp build/bin>] [--torsion <torsion binary>]
        [--n 64] [--port 8091] [--path-add <folder with the CUDA runtime DLLs for llama.cpp>]
        [--reference <frozen reference json> [--dry-run]]

--model is the GGUF file (for a split model, its first shard); it is read for the chat template.

--reference (for example bench/data/qwen4_35b_reference.json) takes llama.cpp's output from a frozen file instead of
running llama-completion: each task's `greedy_text` is the reference text, and `greedy_tokens` its token ids (--n must equal
their count). --llama-bin is then not needed. --dry-run loads and validates the reference against the
prompt file and the chat template, prints a summary and exits, without starting `torsion serve`.

The llama.cpp folder comes from --llama-bin or LLAMA_CPP_BIN. For each of the six chat requests of
bench/data/coding_prompts.json it runs
  - `torsion serve` (started here, on --port, stopped at the end): the request goes to /v1/chat/completions with
    max_tokens = --n, so the server renders the GGUF's chat template and decodes greedily with speculation on;
  - `llama-completion --temp 0 -n <n> --ignore-eos` on the same prompt, rendered by bench/llama_baseline.py with the
    same template (llama.cpp 5d4c8ee crashes in its own chat mode with a system prompt).
and compares the first --n generated tokens as text. If the server splits reasoning from content, the two are joined
back with the closing think tag before comparing.

Exit status 0 if all six prompts agree on the first 64 tokens, which is the gate (spec success criterion) for qwen35.
qwen4exp is gated on logit distance instead (`qwen4exp_logits_are_within_llama_cpp_spread` in qwen4exp_gpu.rs): for it
this comparison is only informative, and it does not pass.
Exact agreement over long runs is not expected: near-tied logits flip on rounding differences between two correct
implementations, so past 64 tokens the first character that differs is only reported, not judged.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import llama_baseline  # noqa: E402  (the chat template renderer and GGUF reader live there)

ROOT = HERE.parent


def die(msg: str) -> None:
    sys.exit(f"error: {msg}")


def post(url: str, body: dict, timeout: int) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Serve:
    """`torsion serve` on 127.0.0.1:port for the lifetime of the `with` block."""

    def __init__(self, exe: Path, port: int, ctx: int, timeout: int, ram_budget: str | None = None):
        self.base = f"http://127.0.0.1:{port}"
        self.log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False, encoding="utf-8")
        cmd = [str(exe), "serve", "--port", str(port), "--ctx", str(ctx)]
        if ram_budget is not None:
            cmd += ["--ram-budget", str(ram_budget)]
        self.proc = subprocess.Popen(cmd, stdout=self.log,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                die(f"torsion serve exited ({self.proc.returncode}):\n{self.tail()}")
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=5) as r:
                    if r.status == 200:
                        return
            except OSError:
                pass
            time.sleep(0.5)
        self.close()
        die("torsion serve did not become ready in time")

    def tail(self) -> str:
        self.log.flush()
        return Path(self.log.name).read_text(encoding="utf-8", errors="replace")[-3000:]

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


def torsion_text(serve: Serve, model: str, messages: list[dict], n: int, timeout: int) -> tuple[str, int]:
    out = post(serve.base + "/v1/chat/completions",
               {"model": model, "messages": messages, "max_tokens": n, "temperature": 0}, timeout)
    msg = out["choices"][0]["message"]
    reasoning, content = msg.get("reasoning_content") or "", msg.get("content") or ""
    # a prompt that already ends in a closed think block (the template's default) gives no reasoning; otherwise the
    # server splits at the closing tag and drops it, and the prompt already supplied the opening one
    text = reasoning + "</think>\n\n" + content if reasoning and content else reasoning + content
    return text, out["usage"]["completion_tokens"]


def llama_text(exe: Path, model: str, prompt: str, n: int, env: dict, timeout: int) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8", newline="") as f:
        # llama.cpp drops one trailing newline from a prompt file, which would turn the template's final "\n\n" into
        # "\n" (another token); one extra newline restores it
        f.write(prompt + "\n" if prompt.endswith("\n") else prompt)
        prompt_file = f.name
    cmd = [str(exe), "-m", model, "-ngl", "99", "-fa", "on", "-no-cnv", "-f", prompt_file, "-n", str(n), "--temp",
           "0", "--ignore-eos", "--no-display-prompt", "--no-warmup"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                           stdin=subprocess.DEVNULL, timeout=timeout)
    finally:
        os.unlink(prompt_file)
    if p.returncode != 0:
        die(f"llama-completion failed ({p.returncode}):\n{p.stderr[-3000:]}")
    return p.stdout


def load_reference(path: Path, tasks: list[dict], template: str, n: int) -> dict[str, str]:
    """name -> llama.cpp's greedy text, from a frozen reference file; dies if the file does not fit this run."""
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data.get("tasks")
    if not isinstance(entries, list) or [e.get("name") for e in entries] != [t["name"] for t in tasks]:
        die(f"{path}: tasks differ from bench/data/coding_prompts.json (names or order)")
    ref = {}
    for e, t in zip(entries, tasks):
        if e["prompt_text"] != llama_baseline.render(template, t["messages"]):
            die(f"{path}: task {e['name']!r}: prompt_text is not what this GGUF's chat template renders")
        pt = e.get("prompt_tokens")
        if not isinstance(pt, list) or not pt or not all(isinstance(x, int) for x in pt):
            die(f"{path}: task {e['name']!r} has missing or malformed prompt_tokens")
        if len(e["greedy_tokens"]) != n:
            die(f"{path}: task {e['name']!r} has {len(e['greedy_tokens'])} greedy tokens, --n is {n}")
        if not e.get("greedy_text"):
            die(f"{path}: task {e['name']!r} has no greedy_text")
        ref[e["name"]] = e["greedy_text"]
    return ref


def check_split_shards(model: Path) -> None:
    """If `model` is shard 1 of a split GGUF (`-00001-of-NNNNN.gguf`), verify all sibling shards exist."""
    import re
    m = re.search(r"-00001-of-(\d{5})\.gguf$", model.name)
    if not m:
        return
    count = int(m.group(1))
    for i in range(2, count + 1):
        sib = model.with_name(model.name.replace("-00001-of-", f"-{i:05d}-of-"))
        if not sib.is_file():
            die(f"split GGUF shard {i}/{count} not found beside shard 1: {sib}")


def agree_len(a: str, b: str) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="GGUF path (read for the chat template, and handed to both)")
    ap.add_argument("--llama-bin", default=os.environ.get("LLAMA_CPP_BIN"),
                    help="llama.cpp build/bin folder (default: $LLAMA_CPP_BIN)")
    ap.add_argument("--torsion", default=None, help="torsion binary (default: target/release/torsion)")
    ap.add_argument("--n", type=int, default=64, help="tokens to compare")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--ram-budget", default=None, help="optional --ram-budget GB passed to torsion serve")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--path-add", action="append", default=[], help="folder prepended to PATH (CUDA runtime DLLs)")
    ap.add_argument("--reference", help="frozen llama.cpp output (json) to compare against instead of running llama.cpp")
    ap.add_argument("--dry-run", action="store_true", help="with --reference: validate the file and exit")
    args = ap.parse_args()

    suffix = ".exe" if os.name == "nt" else ""
    llama: Path | None = None
    if not args.reference:
        if not args.llama_bin:
            die("give --llama-bin or set LLAMA_CPP_BIN to llama.cpp's build/bin folder, or --reference")
        llama = Path(args.llama_bin) / f"llama-completion{suffix}"
        if not llama.is_file():
            die(f"{llama} not found")
    if args.dry_run and not args.reference:
        die("--dry-run needs --reference")
    exe = Path(args.torsion) if args.torsion else ROOT / "target" / "release" / f"torsion{suffix}"
    if not exe.is_file() and not args.dry_run:
        die(f"{exe} not found; build it with `cargo build --release --features cuda` or pass --torsion")
    model = Path(args.model)
    if not model.is_file():
        die(f"{model} is not a file; --model must be a GGUF path")
    check_split_shards(model)
    env = dict(os.environ)
    if args.path_add:
        env["PATH"] = os.pathsep.join(args.path_add + [env.get("PATH", "")])

    tasks = json.loads((ROOT / "bench" / "data" / "coding_prompts.json").read_text(encoding="utf-8"))["tasks"]
    template = llama_baseline.chat_template(str(model))
    agreeing = 0
    if args.reference:
        ref = load_reference(Path(args.reference), tasks, template, args.n)
        if args.dry_run:
            print(f"{args.reference}: {len(ref)} tasks, rendered prompt_text and greedy_tokens count ({args.n}) "
                  f"validated (prompt_tokens present); dry run, nothing started")
            return
    else:
        assert llama is not None
        # llama.cpp first, so that only one of the two holds the GPU at a time
        ref = {t["name"]: llama_text(llama, str(model), llama_baseline.render(template, t["messages"]), args.n, env,
                                     args.timeout) for t in tasks}
    with Serve(exe, args.port, args.ctx, args.timeout, args.ram_budget) as serve:
        for t in tasks:
            ours, n_ours = torsion_text(serve, str(model), t["messages"], args.n, args.timeout)
            theirs = ref[t["name"]]
            k = agree_len(ours, theirs)
            same = ours.strip() == theirs.strip() and n_ours == args.n
            agreeing += same
            print(f"{'MATCH' if same else 'DIFFER':6s} {t['name']:12s} {k:4d} / {len(ours):4d} chars agree "
                  f"({n_ours} tokens)", flush=True)
            if not same:
                print(f"   torsion: {ours[max(0, k - 30):k + 60]!r}\n   llama:   {theirs[max(0, k - 30):k + 60]!r}")
    print(f"\n{agreeing} / {len(tasks)} prompts agree on the first {args.n} tokens")
    sys.exit(0 if agreeing == len(tasks) else 1)


if __name__ == "__main__":
    main()
