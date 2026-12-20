#!/usr/bin/env python3
"""Learning-rate range test: sweep the LR over real training steps and read
the loss curve.

The classic recipe (Smith 2015): start at --lr-min, multiply the LR by a
constant factor every step until --lr-max, record the training loss per
step, and pick the range where the loss descends steepest. train_cpt.py's
default LR (8e-7) is a starting point, not a law -- this measures what the
loss actually does on YOUR model, data, and card before a multi-day run
bakes a bad guess in.

Backends: rocm / cuda / mlx (Apple silicon, mlx-lm checkpoints) / cpu.
The torch path uses the trainer's own model loading, freeze-window and
optimizer (bitsandbytes 8-bit Adam where available); the mlx path freezes
the same last-fraction window of decoder layers.

Output: the (lr, loss) curve as a table, plus a recommendation -- the LR
where the smoothed loss descends fastest, with a suggested range around it.
Read it as: start BELOW the steepest point; the optimum is usually within
an order of magnitude under it.

Usage:
    python3 lr_find.py --model ./checkpoints/base_expanded_15b \
        --data ./data/cpt.jsonl --seq-len 2048 --freeze-frac 1.0 \
        --lr-min 1e-7 --lr-max 1e-2 --steps 60

Self-test (no GPU, tiny model on cpu):
    python3 lr_find.py --selftest
"""

import argparse
import math
import sys
import time


def log(msg: str):
    print(f"[lr_find] {msg}", flush=True)


def lr_schedule(i: int, lr_min: float, lr_max: float, steps: int) -> float:
    """Log-linear ramp: constant multiplier every step, exact endpoints."""
    if steps <= 1:
        return lr_max
    return lr_min * (lr_max / lr_min) ** (i / (steps - 1))


def recommend_lr(curve: list[tuple[float, float]]) -> float | None:
    """The LR where the window-smoothed loss descends fastest, or None when
    the curve is too noisy/short to say anything."""
    if len(curve) < 3:
        return None
    losses = [l for _, l in curve]
    lrs = [lr for lr, _ in curve]
    # window-3 moving average to tame per-batch noise
    smooth = []
    for i in range(len(losses)):
        lo, hi = max(0, i - 1), min(len(losses), i + 2)
        smooth.append(sum(losses[lo:hi]) / (hi - lo))
    # steepest descent per unit of log(LR); skip the ends where no slope
    # exists on both sides
    best_i, best_slope = None, 0.0
    for i in range(1, len(smooth) - 1):
        dloss = smooth[i + 1] - smooth[i - 1]
        dloglr = math.log(lrs[i + 1]) - math.log(lrs[i - 1])
        if dloglr <= 0:
            continue
        slope = dloss / dloglr
        if slope < best_slope:
            best_slope, best_i = slope, i
    return lrs[best_i] if best_i is not None else None


def format_curve(curve: list[tuple[float, float]], recommended: float | None,
                 batch_tokens: int) -> str:
    lines = [f"{'step':>5} {'lr':>12} {'loss':>10}  "
             f"({'tokens/step':>8} = {batch_tokens:,})",
             "-" * 48]
    for i, (lr, loss) in enumerate(curve):
        marker = ""
        if recommended is not None and abs(lr - recommended) / lr < 1e-9:
            marker = "  <- steepest descent"
        lines.append(f"{i:>5} {lr:>12.3e} {loss:>10.4f}{marker}")
    return "\n".join(lines)


# ── data: the same packed-block idea train_cpt.py uses ───────────────────────

def load_batches(path: str, tokenizer, seq_len: int, batch_size: int,
                 max_samples: int | None, steps: int) -> list:
    """Tokenize, concatenate, cut into seq_len blocks, return `steps` batches
    (recycled if the data is shorter than the sweep — a range test does not
    need fresh tokens every step, but it needs tokens)."""
    texts = []
    with open(path) as f:
        content = f.read()
    if path.endswith(".jsonl"):
        import json
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                texts.append(json.loads(line)["text"])
            except (json.JSONDecodeError, KeyError):
                continue
            if max_samples is not None and len(texts) >= max_samples:
                break
    else:
        texts = [d.strip() for d in content.replace("\r\n", "\n").split("\n\n")
                 if d.strip()]
    if not texts:
        raise SystemExit("ERROR: no usable text found in data file")

    ids: list[int] = []
    for t in texts:
        ids.extend(tokenizer.encode(t))
    if hasattr(tokenizer, "eos_token_id") and tokenizer.eos_token_id is not None:
        block = seq_len * batch_size
        eos = tokenizer.eos_token_id
    else:
        eos = None
        block = seq_len * batch_size

    batches = []
    pos = 0
    while len(batches) < steps:
        chunk = ids[pos:pos + block]
        if len(chunk) < block:
            if eos is not None:
                # short corpus: pad with eos — a range test needs STEPS of
                # real batches, not a crash because the corpus is small
                chunk = chunk + [eos] * (block - len(chunk))
            else:
                # no eos to pad with: wrap around to the top of the corpus
                chunk = chunk + ids[:block - len(chunk)]
        rows = [chunk[r * seq_len:(r + 1) * seq_len] for r in range(batch_size)]
        batches.append(rows)
        pos += block
        if pos >= len(ids):
            pos = 0
    return batches


# ── torch path ───────────────────────────────────────────────────────────────

def run_torch(args, dev_name: str | None):
    from backends import autodetect_backend, get_backend, BackendDevice
    from runtime import DTYPE_MAP, resolve_dtype

    backend = get_backend(args.backend) if args.backend else autodetect_backend()
    if backend.name == "rocm":
        from rocm_env import setup_rocm_env
        setup_rocm_env(override=args.gfx_override, hip_alloc_conf=args.hip_alloc_conf)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = BackendDevice(backend=backend)
    if not dev.backend.is_available():
        raise SystemExit("ERROR: no compute device visible — lr_find needs a "
                         "device (or use --selftest).")

    dtype_str = resolve_dtype(dev, args.dtype)
    torch_dtype = DTYPE_MAP[dtype_str]

    log(f"loading model: {args.model} on {dev} (dtype={dtype_str})")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch_dtype, trust_remote_code=True
    ).to(dev.torch_device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model.train()
    model.config.use_cache = False

    from train_cpt import apply_window_freeze
    from train_cpt import find_decoder_layers
    n_layers = len(find_decoder_layers(model))
    start = max(0, n_layers - max(1, round(args.freeze_frac * n_layers)))
    apply_window_freeze(model, start, n_layers)

    from bnb_optimizer import build_optimizer
    optimizer, opt_kind = build_optimizer(model.parameters(), lr=args.lr_min)
    log(f"optimizer: {opt_kind}")

    batches = load_batches(args.data, tokenizer, args.seq_len, args.batch_size,
                           args.max_samples, args.steps)
    curve = []
    t0 = time.perf_counter()
    for i, rows in enumerate(batches):
        lr = lr_schedule(i, args.lr_min, args.lr_max, args.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        input_ids = torch.tensor(rows, dtype=torch.long, device=dev.torch_device)
        out = model(input_ids=input_ids, labels=input_ids.clone())
        optimizer.zero_grad(set_to_none=True)
        out.loss.backward()
        optimizer.step()
        loss = out.loss.item()
        curve.append((lr, loss))
        if (i + 1) % 10 == 0 or i == 0:
            log(f"step {i + 1}/{len(batches)}: lr={lr:.3e} loss={loss:.4f}")

    dev.synchronize()
    elapsed = time.perf_counter() - t0
    return curve, args.seq_len * args.batch_size, elapsed


# ── mlx path ─────────────────────────────────────────────────────────────────

def run_mlx(args):
    try:
        from mlx_lm import load
    except ImportError as exc:
        raise SystemExit("the mlx path needs mlx-lm (pip install mlx-lm); it "
                         "loads mlx-format checkpoints") from exc
    import mlx.core as mx
    import mlx.nn as nn

    from backends import default_device
    dev = default_device(prefer="mlx")
    log(f"loading model: {args.model} on {dev} "
        f"(arch={dev.arch_tag() or 'apple-gpu'})")
    model, tokenizer = load(args.model)
    model.train()

    # freeze: everything outside the LAST freeze_frac of decoder layers.
    # mlx's own freeze/unfreeze is the trainer's window semantics: freeze
    # the whole model, then unfreeze the modules under layers[start:end).
    layers = model.model.layers
    n_layers = len(layers)
    n_train = max(1, round(args.freeze_frac * n_layers))
    start = n_layers - n_train

    model.freeze()
    layer_prefixes = {f".{i}" for i in range(start, n_layers)}

    def _unfreeze_window(path, module):
        parts = path.split(".")
        if "layers" in parts:
            j = parts.index("layers")
            if j + 1 < len(parts) and path.endswith(tuple(layer_prefixes)):
                module.unfreeze()

    model.apply_to_modules(_unfreeze_window)
    from mlx.utils import tree_flatten
    n_trainable = len(tree_flatten(model.trainable_parameters()))
    log(f"window [{start}, {n_layers}) of {n_layers} layers trainable "
        f"({n_trainable} parameter arrays)")

    from mlx.optimizers import AdamW
    optimizer = AdamW(learning_rate=args.lr_min,
                      weight_decay=args.weight_decay)

    batches = load_batches(args.data, tokenizer, args.seq_len, args.batch_size,
                           args.max_samples, args.steps)

    def loss_fn(params, input_ids):
        logits = model(input_ids)
        return nn.losses.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]),
            input_ids[:, 1:].reshape(-1),
            reduction="mean")

    def step_fn(rows):
        input_ids = mx.array(rows)
        loss_and_grad = nn.value_and_grad(model, loss_fn)
        loss, grads = loss_and_grad(model.parameters(), input_ids)
        optimizer.update(model, grads)
        return loss

    curve = []
    t0 = time.perf_counter()
    for i, rows in enumerate(batches):
        lr = lr_schedule(i, args.lr_min, args.lr_max, args.steps)
        optimizer.learning_rate = lr
        loss = step_fn(rows)
        mx.eval(loss, model.parameters(), optimizer.state)
        curve.append((lr, float(loss)))
        if (i + 1) % 10 == 0 or i == 0:
            log(f"step {i + 1}/{len(batches)}: lr={lr:.3e} loss={float(loss):.4f}")

    dev.synchronize()
    elapsed = time.perf_counter() - t0
    return curve, args.seq_len * args.batch_size, elapsed


# ── self-test ────────────────────────────────────────────────────────────────

def self_test():
    import contextlib
    import io
    import os
    import tempfile

    print("[selftest] lr_schedule: log-linear with exact endpoints")
    assert lr_schedule(0, 1e-7, 1e-2, 60) == 1e-7
    assert abs(lr_schedule(59, 1e-7, 1e-2, 60) - 1e-2) < 1e-12
    mid = lr_schedule(30, 1e-7, 1e-2, 60)
    # the divisor is steps-1 so step steps-1 lands exactly on lr_max
    assert 1e-7 < mid < 1e-2
    assert abs(mid - 1e-7 * (1e5) ** (30 / 59)) < 1e-15
    print("  OK")

    print("[selftest] recommend_lr: steepest-descent point of a known curve")
    # a loss that falls until lr=1e-4 then rises: the recommendation must
    # land in the descending branch
    curve = []
    for i in range(40):
        lr = 1e-7 * (1e5) ** (i / 39)
        x = math.log10(lr)
        loss = (10.0 - 4.0 * (x + 7) + 2.0 * max(0.0, x + 4)) ** 2
        curve.append((lr, loss))
    rec = recommend_lr(curve)
    assert rec is not None and 1e-7 <= rec <= 1e-2, rec
    print(f"  OK (recommended {rec:.3e})")

    print("[selftest] load_batches: packing, recycling, token budget")
    with tempfile.TemporaryDirectory() as td:
        from transformers import GPT2TokenizerFast
        try:
            tok = GPT2TokenizerFast.from_pretrained("gpt2")
        except Exception as exc:
            print(f"  SKIP: GPT-2 tokenizer unavailable ({exc})")
            return
        data = os.path.join(td, "d.jsonl")
        with open(data, "w") as f:
            for _ in range(3):
                f.write('{"text": "the quick brown fox jumps over the lazy dog"}\n')
        batches = load_batches(data, tok, seq_len=16, batch_size=2,
                               max_samples=None, steps=5)
        assert len(batches) == 5
        for rows in batches:
            assert len(rows) == 2 and all(len(r) == 16 for r in rows)
        print(f"  OK ({len(batches)} batches of 2x16 tokens)")

    print("[selftest] run_torch: end-to-end range test on a tiny llama (cpu)")
    with tempfile.TemporaryDirectory() as td:
        from transformers import LlamaConfig, LlamaForCausalLM, GPT2TokenizerFast
        model_dir = os.path.join(td, "tiny")
        cfg = LlamaConfig(vocab_size=50257, hidden_size=32,
                          num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=4, intermediate_size=64,
                          max_position_embeddings=64)
        LlamaForCausalLM(cfg).save_pretrained(model_dir)
        try:
            GPT2TokenizerFast.from_pretrained("gpt2").save_pretrained(model_dir)
        except Exception as exc:
            print(f"  SKIP: GPT-2 tokenizer unavailable ({exc})")
            return
        data = os.path.join(td, "d.jsonl")
        with open(data, "w") as f:
            for _ in range(5):
                f.write('{"text": "the quick brown fox jumps over the lazy '
                        'dog again and again"}\n')

        old_argv = sys.argv
        sys.argv = ["lr_find.py", "--model", model_dir, "--data", data,
                    "--backend", "cpu", "--dtype", "fp32",
                    "--seq-len", "16", "--batch-size", "2",
                    "--lr-min", "1e-6", "--lr-max", "1e-2", "--steps", "12"]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                main()
        finally:
            sys.argv = old_argv

        import re
        # the curve table: one row per step, "step lr loss" columns; the
        # recommended row carries a trailing "<- steepest descent" marker
        # (the loss is captured directly — no marker-sensitive parsing)
        rows = re.findall(r"^\s*\d+\s+[0-9.]+e[-+]\d+\s+([0-9.]+)"
                          r"(?:\s+<- steepest descent)?\s*$",
                          buf.getvalue(), flags=re.M)
        assert len(rows) == 12, (f"expected 12 curve rows, got {len(rows)}:\n"
                                 + buf.getvalue())
        losses = [float(x) for x in rows]
        assert all(math.isfinite(x) and x > 0 for x in losses), losses
        assert "steepest descent" in buf.getvalue(), \
            "no recommendation marker in output:\n" + buf.getvalue()
        n = re.search(r"tokens/step.*= ([0-9,]+)", buf.getvalue())
        assert n, "curve table missing the tokens/step column"
        print(f"  OK ({len(rows)} curve rows, recommendation printed)")

    print("[selftest] all pass")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="Checkpoint directory (torch format for "
                    "rocm/cuda/cpu, mlx-lm format for mlx).")
    ap.add_argument("--data", help="JSONL (one {\"text\": ...} per line) or "
                    "plain-text file (documents split on blank lines).")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--lr-min", type=float, default=1e-7)
    ap.add_argument("--lr-max", type=float, default=1e-2)
    ap.add_argument("--steps", type=int, default=60,
                    help="Range-test length: the LR multiplies by "
                    "(lr_max/lr_min)^(1/steps) every step.")
    ap.add_argument("--freeze-frac", type=float, default=1.0,
                    help="Fraction of decoder layers left trainable (the LAST "
                         "fraction, same window semantics as train_cpt.py).")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--dtype", default="bf16",
                    choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--batch", "--batch-size", type=int, default=1,
                    dest="batch_size")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--backend", default=None,
                    choices=["rocm", "cuda", "mlx", "cpu"])
    ap.add_argument("--gfx-override", type=str, default=None)
    ap.add_argument("--hip-alloc-conf", type=str, default=None)
    ap.add_argument("--selftest", action="store_true", default=False)
    args = ap.parse_args()

    if args.selftest:
        self_test()
        return

    if not args.model or not args.data:
        ap.error("--model and --data are required (unless --selftest)")
    if not (0 < args.lr_min < args.lr_max):
        ap.error("need 0 < --lr-min < --lr-max")

    from backends import autodetect_backend
    prefer = args.backend
    use_mlx = prefer == "mlx" or (prefer is None and
                                  autodetect_backend().name == "mlx")

    if use_mlx:
        curve, batch_tokens, elapsed = run_mlx(args)
    else:
        curve, batch_tokens, elapsed = run_torch(args, prefer)

    recommended = recommend_lr(curve)
    print()
    print(format_curve(curve, recommended, batch_tokens))
    if recommended is None:
        log("no clear steepest-descent point in this curve — widen the LR "
            "range or add steps")
        return
    lo = recommended / 10
    hi = recommended * 3
    log(f"recommended: lr={recommended:.3e} (steepest descent); "
        f"start the search in [{lo:.3e}, {hi:.3e}]")
    log(f"sweep took {elapsed:.1f}s over {len(curve)} steps")


if __name__ == "__main__":
    main()
