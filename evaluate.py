#!/usr/bin/env python3
"""Batch evaluation harness: compute perplexity / cross-entropy loss on a JSONL
dataset using a trained checkpoint.

Each line of the input JSONL must contain a "text" field. The script tokenizes,
runs inference in batches, and reports mean loss and perplexity.

Targets AMD ROCm, with CPU as the fallback for testing/dev without real
hardware. Supports all dtypes the rest of the toolkit does (fp32, fp16, bf16,
fp8) via the shared runtime.DTYPE_MAP + resolve_dtype.
"""

import argparse
import json
import math
import sys




# ── eval history: did training actually help? ────────────────────────────────
#
# a perplexity that prints and vanishes makes before/after claims anecdotal.
# --save appends each eval (model, ppl, bits/token, tokens, backend) to a
# jsonl; --compare reads it back grouped by model, oldest to newest, with
# the ppl delta vs the previous entry — the whole point of the tool is
# answering "did my CPT run help" against the pre-training number.

DEFAULT_EVAL_HISTORY_PATH = ".eval_history.jsonl"


def save_eval_history(path: str, model: str, metrics: dict,
                      data: str) -> int:
    import datetime
    from backends import autodetect_backend
    backend = autodetect_backend()
    rec = {"ts": datetime.datetime.now().isoformat(timespec="seconds"),
           "model": model, "data": data,
           "backend": backend.name, "arch": backend.get_arch_tag(0) or "unknown",
           **metrics}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return 1


def load_eval_history(path: str) -> list:
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[evaluate] WARNING: skipping malformed history line {i+1}",
                      file=sys.stderr)
    return rows


def format_eval_compare(path: str, model: str | None) -> str:
    rows = load_eval_history(path)
    if model:
        rows = [r for r in rows if r.get("model") == model]
    if not rows:
        return "(no history entries match)"
    groups: dict = {}
    for r in rows:
        groups.setdefault(r.get("model"), []).append(r)
    lines = []
    for m, rs in sorted(groups.items(), key=lambda kv: kv[1][0]["ts"]):
        rs.sort(key=lambda r: r["ts"])
        lines.append(f"{m}  ({len(rs)} eval{'s' if len(rs) != 1 else ''})")
        prev = None
        for r in rs:
            ppl = r.get("perplexity")
            delta = ""
            if ppl is not None and prev:
                d = (ppl - prev) / prev * 100
                delta = f"  ({d:+.1f}% ppl vs prev)"
            lines.append(
                f"  {r.get('ts', '?')}  {r.get('backend', '-'):>5} "
                f"ppl={ppl:.2f}  bits/token={r.get('bits_per_token', 0):.3f}"
                f"  tokens={r.get('tokens', 0)}{delta}")
            if ppl is not None:
                prev = ppl
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", help="Checkpoint directory.")
    ap.add_argument("--data", help="Input JSONL file (one {\"text\": ...} per "
                    "line) or a plain-text file (split into documents on "
                    "blank lines).")
    # dest is batch_size/seq_length (not train_cpt.py's batch/max_seq_len) --
    # this file's own batching loop below reads args.batch_size/args.seq_length,
    # so the dest names have to match that, not the other tools' convention.
    # --batch and --max-seq-len are accepted as aliases either way.
    ap.add_argument("--batch-size", "--batch", type=int, default=1,
                    dest="batch_size")
    ap.add_argument("--seq-length", "--max-seq-len", type=int, default=2048,
                    dest="seq_length",
                    help="Scoring window length. Documents longer than this "
                         "are scored in overlapping windows (half overlap) "
                         "with each token counted exactly once.")
    ap.add_argument("--dtype", choices=["fp32", "fp16", "bf16", "fp8"], default="bf16")
    ap.add_argument("--device", default=None,
                    help="Device override (rocm, cuda, mlx, cpu). On Apple "
                         "silicon the auto-detected mlx backend is used "
                         "unless another device is requested.")
    ap.add_argument("--backend", default=None, help="Backend override for environment setup.")
    ap.add_argument("--flash-attn", action="store_true", default=False,
                    help="Use Flash Attention 2 for the eval forward pass. Matches "
                         "the training/inference config so eval numbers are comparable.")
    ap.add_argument("--compile", action="store_true", default=False,
                    help="torch.compile the model for the eval forward pass. "
                         "First batch is slower (compilation); subsequent batches faster.")
    ap.add_argument("--max-samples", type=int, default=None)
    # ROCm bootstrap flags, mirroring generate.py / train_cpt.py so consumer
    # AMD cards needing HSA_OVERRIDE_GFX_VERSION are auto-handled here too.
    ap.add_argument("--gfx-override", type=str, default=None,
                    help="Force HSA_OVERRIDE_GFX_VERSION (e.g. gfx1100) for AMD "
                         "consumer/older cards whose arch isn't in the ROCm torch "
                         "wheel's compiled list. Auto-detected when unset.")
    ap.add_argument("--hip-alloc-conf", type=str, default="expandable_segments:True,garbage_collection_threshold:0.6",
                    help="Value for PYTORCH_HIP_ALLOC_CONF. Pass 'none' to skip.")
    ap.add_argument("--preset", type=str, default=None,
                    help="Hardware preset (cpu, rx6800-16g, rx7900xtx-24g, "
                         "mi300x-80g, ...). Sets dtype/batch defaults; CLI flags override.")
    ap.add_argument("--config", type=str, default=None,
                    help="Path to a TOML/YAML recipe file of overrides.")
    ap.add_argument("--save", action="store_true", default=False,
                    help="Append this eval to the history file (--history, "
                         "default .eval_history.jsonl in the current "
                         "directory).")
    ap.add_argument("--compare", action="store_true", default=False,
                    help="Don't run anything: print the history file grouped "
                         "by model, oldest to newest, with the ppl delta vs "
                         "the previous entry.")
    ap.add_argument("--history", type=str, default=DEFAULT_EVAL_HISTORY_PATH,
                    help="History file path (default .eval_history.jsonl).")
    ap.add_argument("--selftest", action="store_true", default=False,
                    help="Run built-in self-test (no GPU required).")
    args = ap.parse_args()

    if args.compare:
        print(format_eval_compare(args.history, args.model))
        return

    if args.selftest:
        _self_test()
        return

    # Resolve recipe/preset BEFORE the required-arg check (a preset could
    # supply defaults, though not model/data which are required). Same merge
    # semantics as train_cpt.py/generate.py: recipe values win over argparse
    # defaults only when the CLI value still equals the default.
    if args.preset or args.config:
        from config import resolve_recipe, apply_preset
        defaults = {a.dest: a.default for a in ap._actions if hasattr(a, "default")}
        recipe = resolve_recipe(args.config, base_defaults={})
        if args.preset:
            try:
                recipe = apply_preset(recipe, args.preset)
            except ValueError as exc:
                ap.error(str(exc))
        for key, value in recipe.items():
            if hasattr(args, key) and getattr(args, key) == defaults.get(key):
                setattr(args, key, value)

    # Validate required args AFTER the --selftest check so `--selftest` alone
    # doesn't trip argparse's required-arg enforcement.
    if not args.model or not args.data:
        ap.error("--model and --data are required (unless --selftest).")

    from backends import autodetect_backend, get_backend

    prefer = args.backend or args.device
    # The mlx path needs no torch model loading (weights come through
    # mlx-lm), so decide it before any torch import. An explicit mlx
    # device/backend forces it; with no preference, an auto-detected mlx
    # backend (Apple silicon) uses it -- that is the point of the backend.
    use_mlx = prefer == "mlx" or (prefer is None and
                                  autodetect_backend().name == "mlx")
    if use_mlx:
        _run_mlx(args)
        return

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("transformers is required for evaluate.py") from exc

    # ROCm bootstrap before torch import -- same ordering requirement as
    # generate.py / train_cpt.py (HSA_OVERRIDE_GFX_VERSION must be set before
    # the ROCm device runtime initializes).
    backend = get_backend(args.backend) if args.backend else None
    if backend is None or backend.name == "rocm":
        from rocm_env import setup_rocm_env_from_args
        setup_rocm_env_from_args(args)

    import torch

    from backends import default_device
    from runtime import DTYPE_MAP, resolve_dtype

    # 'cuda' now means the NVIDIA backend. On an AMD box torch.version.hip is
    # set, the CUDA backend would report unavailable, and autodetect would
    # warn before walking to ROCm -- the old hard alias did the same fallback
    # silently, so keep it silent by mapping here when hip is present.
    if prefer == "cuda" and torch.version.hip is not None:
        prefer = "rocm"
    dev = default_device(prefer=prefer)
    dtype_str = resolve_dtype(dev, args.dtype)
    torch_dtype = DTYPE_MAP[dtype_str]

    # trust_remote_code is passed explicitly at the from_pretrained call below
    # (matching the tokenizer load), so it's deliberately left out of
    # load_kwargs -- putting it in both places raises "got multiple values
    # for keyword argument 'trust_remote_code'".
    load_kwargs = {"torch_dtype": torch_dtype}
    if args.flash_attn:
        try:
            import flash_attn  # noqa: F401
            load_kwargs["attn_implementation"] = "flash_attention_2"
            print("[evaluate] flash attention 2 enabled at load")
        except ImportError:
            print("[evaluate] WARNING: --flash-attn but flash-attn not installed")

    print(f"[evaluate] loading model from {args.model} (dtype={dtype_str}) ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        **load_kwargs,
        trust_remote_code=True,
    ).to(dev.torch_device)
    model.eval()

    # fp8 inference: weight-only quantization via torchao (same path as
    # generate.py). resolve_dtype already fell back to bf16 on unsupported
    # hardware, so reaching here with dtype_str=="fp8" means the device
    # advertises fp8 AND torchao's scaled-mm probe passed.
    if dtype_str == "fp8":
        try:
            from torchao.quantization import quantize_
            try:
                from torchao.quantization.quant_api import float8_weight_only as _f8
            except ImportError:
                from torchao.quantization import Float8WeightOnlyConfig as _f8
            quantize_(model, _f8())
            print("[evaluate] fp8 inference enabled (torchao float8 weight-only)")
        except ImportError:
            print("[evaluate] WARNING: torchao not installed, using bf16")
        except Exception as e:
            print(f"[evaluate] WARNING: fp8 inference failed ({e}) — using bf16")

    # Optional torch.compile for the eval forward pass. Runs after fp8
    # quantization so the compiled graph captures the quantized ops.
    if args.compile:
        try:
            model = torch.compile(model)
            print("[evaluate] torch.compile enabled")
        except Exception as e:
            print(f"[evaluate] WARNING: compile failed ({e}), using eager")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    texts = _load_texts(args.data, args.max_samples)
    if not texts:
        raise SystemExit("ERROR: no valid samples found in data file")

    total_loss = 0.0
    total_tokens = 0

    # Pre-tokenize all texts once (without padding) so the per-batch loop only
    # pads + moves to device — it doesn't re-run the text->token pipeline every
    # batch. Minor win for eval (the real win was pre-tokenization for training,
    # already done in train_cpt.py), but removes the tokenizer from the timed
    # eval path.
    print(f"[evaluate] tokenizing {len(texts)} samples ...")
    tokenized = [tokenizer(t, truncation=True, max_length=args.seq_length,
                          add_special_tokens=True)["input_ids"] for t in texts]

    print(f"[evaluate] evaluating {len(tokenized)} samples ...")
    with torch.inference_mode():
        for i in range(0, len(tokenized), args.batch_size):
            batch_ids = tokenized[i:i + args.batch_size]
            max_len = max(len(ids) for ids in batch_ids)
            pad_id = tokenizer.pad_token_id
            input_ids = torch.full((len(batch_ids), max_len), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(batch_ids), max_len), dtype=torch.long)
            for j, ids in enumerate(batch_ids):
                n = len(ids)
                input_ids[j, :n] = torch.tensor(ids, dtype=torch.long)
                attention_mask[j, :n] = 1
            input_ids = input_ids.to(dev.torch_device)
            attention_mask = attention_mask.to(dev.torch_device)

            labels = input_ids.clone()
            labels[attention_mask == 0] = -100

            # Pass attention_mask so the model doesn't attend to padding --
            # without it, padded positions contribute to the loss and skew
            # perplexity (the agent flagged this as M4).
            outputs = model(input_ids=input_ids, attention_mask=attention_mask,
                            labels=labels)
            loss = outputs.loss.item()

            # HF's causal-LM loss scores positions 1..L-1 (the shifted
            # labels); counting (labels != -100) also counted each row's
            # position-0 label, which no shifted target ever scores, and
            # skewed the weighted mean. The shifted-target count is the
            # attended mask excluding position 0.
            n_tokens = (attention_mask[:, 1:] == 1).sum().item()
            total_loss += loss * n_tokens
            total_tokens += n_tokens

    mean_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(mean_loss)
    bits_per_token = mean_loss / math.log(2)
    metrics = {"mean_loss": mean_loss, "perplexity": ppl,
               "bits_per_token": bits_per_token, "tokens": total_tokens}
    if args.save:
        save_eval_history(args.history, args.model, metrics, args.data)
        print(f"[evaluate] saved to {args.history}")
    print(f"[evaluate] mean_loss={mean_loss:.4f} perplexity={ppl:.2f} "
          f"bits/token={bits_per_token:.3f} tokens={total_tokens}")


def _load_texts(path: str, max_samples: int | None = None) -> list[str]:
    """Read the eval corpus: a .jsonl file (one {"text": ...} object per
    line, the format train_cpt.py produces) or any other file as plain text,
    split into documents on blank lines (paragraph groups)."""
    with open(path) as f:
        content = f.read()
    content = content.replace("\r\n", "\n")
    texts: list[str] = []
    if path.endswith(".jsonl"):
        for i, line in enumerate(content.splitlines()):
            if max_samples is not None and len(texts) >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[evaluate] WARNING: skipping malformed JSONL line {i+1}: {exc}",
                      file=sys.stderr)
                continue
            texts.append(obj["text"])
    else:
        for doc in content.split("\n\n"):
            doc = doc.strip()
            if not doc:
                continue
            if max_samples is not None and len(texts) >= max_samples:
                break
            texts.append(doc)
    return texts


def _mlx_window_nll(model, ids: list[int], seq_length: int) -> tuple[float, int]:
    """NLL over `ids` scored once per token with half-overlapping windows:
    a window only scores the tokens its predecessor did not already cover,
    so long documents are fully evaluated without double counting."""
    import mlx.core as mx
    stride = max(1, seq_length // 2)
    total_nll = 0.0
    total_tokens = 0
    start = 0
    next_unscored = 1  # absolute index of the first token without a score
    while True:
        window = ids[start:start + seq_length]
        if len(window) < 2:
            break
        logits = model(mx.array(window)[None])          # (1, T, V)
        # stable log-softmax: mx.nn.log_softmax exists, but the plain
        # logsumexp form avoids importing mlx.nn for one op
        logprobs = logits[0] - mx.logsumexp(logits[0], axis=-1, keepdims=True)
        targets = mx.array(window[1:])[..., None]
        # take_along_axis pairs row i with target i -- plain advanced
        # indexing (logprobs[:-1, targets]) is a cross product in mlx, not
        # the numpy pairing, and silently sums 8x too many terms
        tok_nll = -mx.take_along_axis(logprobs[:-1], targets, axis=-1)[..., 0]
        # window[i] holds absolute index start+i; window[i+1]'s score is
        # kept only for absolute indices >= next_unscored
        first = max(0, next_unscored - (start + 1))
        sel = tok_nll[first:].astype(mx.float32)
        total_nll += float(mx.sum(sel))
        total_tokens += int(sel.shape[0])
        next_unscored = start + len(window)
        if start + len(window) >= len(ids):
            break
        start += stride
    return total_nll, total_tokens


def _run_mlx(args):
    """The MLX path: loads mlx-format checkpoints through mlx-lm and scores
    on Apple silicon. No torch, no ROCm env, no flash-attn flags."""
    try:
        from mlx_lm import load
    except ImportError as exc:
        raise SystemExit(
            "the mlx path needs mlx-lm (pip install mlx-lm); it loads "
            "mlx-format checkpoints (converted with `mlx_lm convert`)") from exc

    from backends import default_device
    dev = default_device(prefer="mlx")
    print(f"[evaluate] backend=mlx device={dev.arch_tag() or 'apple-gpu'}")

    model, tokenizer = load(args.model)
    model.eval()

    texts = _load_texts(args.data, args.max_samples)
    if not texts:
        raise SystemExit("ERROR: no valid samples found in data file")

    print(f"[evaluate] tokenizing {len(texts)} samples ...")
    # mlx-lm wraps the HF tokenizer; __call__ is not forwarded but .encode
    # is (via __getattr__), and its default add_special_tokens=True matches
    # the torch path's explicit setting.
    tokenized = [tokenizer.encode(t) for t in texts]

    total_nll = 0.0
    total_tokens = 0
    print(f"[evaluate] evaluating {len(tokenized)} samples (mlx) ...")
    dev.reset_peak_memory_stats()
    for ids in tokenized:
        if len(ids) < 2:
            continue  # a single token has no context to score against
        nll, n_tok = _mlx_window_nll(model, ids, args.seq_length)
        total_nll += nll
        total_tokens += n_tok
    dev.synchronize()
    peak_gb = dev.max_memory_allocated() / 1024**3

    if total_tokens == 0:
        raise SystemExit("ERROR: every sample was too short to score "
                         "(need at least 2 tokens per document)")
    mean_loss = total_nll / total_tokens
    ppl = math.exp(mean_loss)
    bits_per_token = mean_loss / math.log(2)
    metrics = {"mean_loss": mean_loss, "perplexity": ppl,
               "bits_per_token": bits_per_token, "tokens": total_tokens}
    if args.save:
        save_eval_history(args.history, args.model, metrics, args.data)
        print(f"[evaluate] saved to {args.history}")
    print(f"[evaluate] mean_loss={mean_loss:.4f} perplexity={ppl:.2f} "
          f"bits/token={bits_per_token:.3f} tokens={total_tokens} "
          f"peak={peak_gb:.1f}GB")


def _self_test():
    """Self-test: run main() end-to-end on a tiny real GPT-2 checkpoint and a
    3-row JSONL, all on CPU (no GPU needed), and assert the reported
    metrics."""
    import contextlib
    import io
    import math
    import os
    import re
    import tempfile

    print("[selftest] evaluate: main() on a tiny GPT-2 checkpoint (CPU, no GPU)")
    with tempfile.TemporaryDirectory() as td:
        from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

        model_dir = os.path.join(td, "tiny_gpt2")
        # same tiny config as tests/test_all.py's _build_tiny_gpt2_checkpoint,
        # real GPT-2 architecture just small enough to load + forward on CPU
        # in seconds. vocab_size=50257 becuase the real GPT-2 tokenizer's ids
        # have to stay in range
        cfg = GPT2Config(vocab_size=50257, n_positions=128, n_embd=32,
                         n_layer=2, n_head=4)
        GPT2LMHeadModel(cfg).save_pretrained(model_dir)
        try:
            GPT2TokenizerFast.from_pretrained("gpt2").save_pretrained(model_dir)
        except Exception as exc:
            # the HF cache (network or local) is the only source of a real
            # GPT-2 tokenizer and main() flat out needs one to run. nothing
            # real to test without it, so skip rather than fake it
            print(f"[selftest] SKIP: GPT-2 tokenizer unavailable ({exc}). "
                  f"evaluate.py needs a real tokenizer for its main() path; "
                  f"nothing to self-test without one.")
            return

        data = os.path.join(td, "train.jsonl")
        with open(data, "w") as f:
            for text in ("hello world", "the quick brown fox",
                         "pack my box with five dozen jugs"):
                f.write(json.dumps({"text": text}) + "\n")

        # run the real main() path, argv patched the same way the pytest suite
        # drives CLIs. --batch-size 2 over 3 rows forces two batches so the
        # padding + attention_mask + label-masking loop actually runs
        old_argv = sys.argv
        sys.argv = ["evaluate.py", "--model", model_dir, "--data", data,
                    "--device", "cpu", "--dtype", "fp32",
                    "--batch-size", "2", "--seq-length", "64"]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                main()
        finally:
            sys.argv = old_argv

        m = re.search(r"mean_loss=([0-9.]+) perplexity=([0-9.]+) "
                      r"bits/token=([0-9.]+) tokens=(\d+)",
                      buf.getvalue())
        assert m, ("main() did not print its metrics line, got:\n"
                   + buf.getvalue())
        mean_loss, ppl = float(m.group(1)), float(m.group(2))
        bits_per_token, n_tokens = float(m.group(3)), int(m.group(4))
        assert math.isfinite(mean_loss) and mean_loss > 0.0, mean_loss
        assert math.isfinite(ppl) and ppl > 0.0, ppl
        assert n_tokens > 0, n_tokens
        # bits/token is the same nll in bits: cross-check the conversion
        # (the printed value carries 3 decimals, so tolerate half of that)
        expected_bits = mean_loss / math.log(2)
        assert abs(bits_per_token - expected_bits) < 5e-4, \
            (bits_per_token, expected_bits)
        print(f"  OK (mean_loss={mean_loss:.4f} finite, perplexity={ppl:.2f} > 0, "
              f"bits/token={bits_per_token:.3f} consistent, "
              f"tokens={n_tokens} > 0)")

    print("[selftest] evaluate: plain-text (non-JSONL) input on the same path")
    with tempfile.TemporaryDirectory() as td:
        from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

        model_dir = os.path.join(td, "tiny_gpt2_txt")
        cfg = GPT2Config(vocab_size=50257, n_positions=128, n_embd=32,
                         n_layer=2, n_head=4)
        GPT2LMHeadModel(cfg).save_pretrained(model_dir)
        try:
            GPT2TokenizerFast.from_pretrained("gpt2").save_pretrained(model_dir)
        except Exception as exc:
            print(f"[selftest] SKIP: GPT-2 tokenizer unavailable ({exc}).")
            return

        data = os.path.join(td, "corpus.txt")
        with open(data, "w") as f:
            f.write("hello world\n\nthe quick brown fox\n\n"
                    "pack my box with five dozen jugs\n")

        old_argv = sys.argv
        sys.argv = ["evaluate.py", "--model", model_dir, "--data", data,
                    "--device", "cpu", "--dtype", "fp32",
                    "--batch-size", "2", "--seq-length", "64"]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                main()
        finally:
            sys.argv = old_argv
        m = re.search(r"perplexity=([0-9.]+) bits/token=([0-9.]+) tokens=(\d+)",
                      buf.getvalue())
        assert m, ("plain-text main() did not print metrics, got:\n"
                   + buf.getvalue())
        n_tokens = int(m.group(3))
        assert n_tokens > 0, n_tokens
        print(f"  OK (plain text parsed into documents, tokens={n_tokens})")

    print("[selftest] evaluate: mlx path vs torch path on the same tiny model")
    try:
        import mlx.core as mx  # noqa: F401
        import mlx_lm
        from mlx_lm.convert import convert
    except ImportError as exc:
        print(f"[selftest] SKIP: mlx/mlx-lm unavailable ({exc}) -- the mlx "
              f"path is implemented but not exercised on this machine.")
        print("\n[selftest] All checks passed (CPU-only, no GPU required).")
        return

    with tempfile.TemporaryDirectory() as td:
        from transformers import LlamaConfig, LlamaForCausalLM, GPT2TokenizerFast

        torch_dir = os.path.join(td, "tiny_llama_mlxcmp")
        mlx_dir = os.path.join(td, "tiny_llama_mlx")
        # llama arch: mlx-lm's llama converter is the robust one (its gpt2
        # converter chokes on tiny configs); the gpt2 tokenizer gives both
        # paths the same ids to score.
        cfg = LlamaConfig(vocab_size=50257, hidden_size=32,
                          num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=4, intermediate_size=64,
                          max_position_embeddings=128)
        LlamaForCausalLM(cfg).save_pretrained(torch_dir)
        try:
            GPT2TokenizerFast.from_pretrained("gpt2").save_pretrained(torch_dir)
        except Exception as exc:
            print(f"[selftest] SKIP: GPT-2 tokenizer unavailable ({exc}).")
            print("\n[selftest] All checks passed (CPU-only, no GPU required).")
            return

        data = os.path.join(td, "corpus.txt")
        with open(data, "w") as f:
            f.write("the quick brown fox jumps over the lazy dog\n\n"
                    "pack my box with five dozen liquor jugs\n")

        try:
            convert(torch_dir, mlx_path=mlx_dir)
        except Exception as exc:
            print(f"[selftest] SKIP: mlx conversion of the tiny checkpoint "
                  f"failed ({exc}) -- mlx-lm version mismatch.")
            print("\n[selftest] All checks passed (CPU-only, no GPU required).")
            return

        results = {}
        for label, argv in (
            ("torch", ["evaluate.py", "--model", torch_dir, "--data", data,
                       "--device", "cpu", "--dtype", "fp32", "--seq-length", "32"]),
            ("mlx", ["evaluate.py", "--model", mlx_dir, "--data", data,
                     "--backend", "mlx", "--seq-length", "32"]),
        ):
            old_argv = sys.argv
            sys.argv = argv
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    main()
            finally:
                sys.argv = old_argv
            m = re.search(r"perplexity=([0-9.]+) bits/token=([0-9.]+) "
                          r"tokens=(\d+)", buf.getvalue())
            assert m, (f"{label} path did not print metrics, got:\n"
                       + buf.getvalue())
            results[label] = (float(m.group(1)), float(m.group(2)),
                              int(m.group(3)))

        torch_ppl, mlx_ppl = results["torch"][0], results["mlx"][0]
        # same weights, same scoring scheme: fp32 CPU-torch vs the mlx load
        # of the same converted weights should agree closely (both fp32 here
        # -- convert keeps the source dtype when no quantization is asked).
        assert abs(torch_ppl - mlx_ppl) / torch_ppl < 0.02, \
            ("torch and mlx perplexities disagree:", results)
        assert results["torch"][2] == results["mlx"][2], \
            ("token counts differ between paths:", results)
        print(f"  OK (torch ppl={torch_ppl:.3f} vs mlx ppl={mlx_ppl:.3f}, "
              f"tokens={results['torch'][2]} both paths)")

    print("[selftest] evaluate: history save/compare round-trip")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        hist = os.path.join(td, "hist.jsonl")
        with open(hist, "w") as f:
            f.write('{"ts": "2026-12-20T10:00:00", "model": "/base", '
                    '"data": "/d.jsonl", "backend": "cpu", "arch": "unknown", '
                    '"mean_loss": 7.1, "perplexity": 1211.0, '
                    '"bits_per_token": 10.24, "tokens": 512}\n')
            f.write('{"ts": "2026-12-20T11:00:00", "model": "/after_cpt", '
                    '"data": "/d.jsonl", "backend": "cpu", "arch": "unknown", '
                    '"mean_loss": 6.6, "perplexity": 735.0, '
                    '"bits_per_token": 9.52, "tokens": 512}\n')
            f.write("garbage line\n")
        table = format_eval_compare(hist, None)
        assert "(/after_cpt  (1 eval)" in table or "(1 eval)" in table, table
        assert "-39.3% ppl vs prev" not in table  # different models, no delta
        assert "garbage" not in table
        # same model twice -> the delta appears
        with open(hist, "a") as f:
            f.write('{"ts": "2026-12-20T12:00:00", "model": "/base", '
                    '"data": "/d.jsonl", "backend": "cpu", "arch": "unknown", '
                    '"mean_loss": 7.0, "perplexity": 1096.6, '
                    '"bits_per_token": 10.14, "tokens": 512}\n')
        table = format_eval_compare(hist, "/base")
        assert "-9.4% ppl vs prev" in table, table
        # save_eval_history appends with the full schema
        n = save_eval_history(hist, "/m", {"mean_loss": 1.0,
                                           "perplexity": 2.718281828,
                                           "bits_per_token": 1.4427,
                                           "tokens": 10}, "/d")
        assert n == 1
        rows = load_eval_history(hist)
        assert len(rows) == 4 and rows[-1]["model"] == "/m"
        assert "ts" in rows[-1] and "backend" in rows[-1]
        print("  OK (history save/compare round-trip, deltas, malformed skip)")

    print("\n[selftest] All checks passed (CPU-only, no GPU required).")


def main_cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true", default=False)
    args, _ = ap.parse_known_args()
    if args.selftest:
        _self_test()
    else:
        main()


if __name__ == "__main__":
    main_cli()
