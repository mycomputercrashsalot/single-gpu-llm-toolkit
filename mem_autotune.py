#!/usr/bin/env python3
"""Memory-budget autotuner for full-parameter fine-tuning.

Given a model and a VRAM budget, searches (freeze-window x grad-checkpoint x
batch) for the training configuration with the highest measured throughput
that fits. Replaces the manual folklore ("freeze 60% and turn on
checkpointing and pray") with a measured search.

The freeze window follows train_cpt.py's semantics: freeze everything, then
unfreeze the LAST fraction of decoder layers (continued pretraining trains
the top; embeddings and the LM head stay frozen). Gradient checkpointing
toggles the same `gradient_checkpointing_enable` call the trainer uses.

The search core (`autotune_search`) takes a `measure(config) -> dict`
callable, so the logic is unit-testable without any model or GPU: the
selftest drives it with a synthetic measurer whose memory/floor behavior
mirrors real hardware. The real measurer loads the model the same way
benchmark.py does (same optimizer path, same dummy-data step loop) and
catches CUDA OOM during the batch probe.

Memory accounting is exact on cuda/rocm (torch allocator peaks). On mps/cpu
there is no allocator peak API — the real mode there reports allocation as
None and only the OOM signal prunes; treat results as best-effort until a
CUDA-class device runs it.

Usage:
    python3 mem_autotune.py --model ./checkpoints/base_expanded_15b \
        --budget-gb 70 --seqlen 2048 --dtype bf16 \
        --freeze-windows "0.3,0.5,0.7,1.0" --ckpt "0,1"

Self-test (no model/GPU — exercises the search logic with a mock):
    python3 mem_autotune.py --selftest
"""

import argparse
import time


def log(msg: str):
    print(f"[autotune] {msg}", flush=True)


def parse_freeze_windows(s: str) -> list[float]:
    """'0.3,0.5,1.0' -> [0.3, 0.5, 1.0]; each fraction is the share of decoder
    layers left trainable (window = the LAST fraction of layers)."""
    out = []
    for part in s.split(","):
        v = float(part.strip())
        if not 0.0 < v <= 1.0:
            raise ValueError(f"freeze fraction must be in (0, 1]: {v}")
        out.append(v)
    return sorted(set(out))


def freeze_window_for(frac: float, n_layers: int) -> tuple[int, int]:
    """The [start, end) decoder-layer window for a trainable fraction `frac`
    — the LAST `frac` of layers. Returns end=None-style n for the full model."""
    n_train = max(1, round(frac * n_layers))
    start = n_layers - n_train
    return start, n_layers


# ── analytical memory model ──────────────────────────────────────────────────
#
# peak ≈ weights + grads + optimizer_state + activations, with the activation
# term derived from the model config and scaled by a per-device calibration
# constant fitted from one real measurement. good enough to RANK configs and
# pick a starting batch without touching the gpu; the ranking is what the
# tuner needs, and the calibration absorbs the constant-factor error.

def model_config_summary(model) -> dict:
    """The numbers the memory formula needs, straight off a loaded model."""
    import torch
    n_params = sum(p.numel() for p in model.parameters())
    dtype_bytes = 2  # bf16/fp16 training paths; fp8 conversions lower this
    for p in model.parameters():
        dtype_bytes = max(1, p.element_size())
        break
    layers = None
    try:
        from train_cpt import find_decoder_layers
        layers = find_decoder_layers(model)
    except Exception:
        layers = None
    cfg = getattr(model, "config", None)
    hidden = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", 0)
    intermediate = getattr(cfg, "intermediate_size", 0) or 4 * hidden
    return {
        "n_params": n_params,
        "n_layers": len(layers) if layers else getattr(cfg, "num_hidden_layers",
                                                       getattr(cfg, "n_layer", 0)),
        "hidden": hidden,
        "intermediate": intermediate,
        "dtype_bytes": dtype_bytes,
    }


def config_only_summary(model_path: str) -> dict:
    """Same summary from the config alone — no weights loaded (--dry-run)."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    hidden = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", 0)
    intermediate = getattr(cfg, "intermediate_size", 0) or 4 * hidden
    n_layers = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer", 0)
    vocab = getattr(cfg, "vocab_size", 0)
    # parameter arithmetic: embeddings (tied: once) + per-layer attn (4h²) +
    # mlp (3h·i) + lm head (untied adds vocab×hidden)
    tied = getattr(cfg, "tie_word_embeddings", True)
    per_layer = 4 * hidden * hidden + 3 * hidden * intermediate
    n_params = vocab * hidden * (1 if tied else 2) + n_layers * per_layer
    return {"n_params": n_params, "n_layers": n_layers, "hidden": hidden,
            "intermediate": intermediate, "dtype_bytes": 2,
            "approx": True}


def estimate_memory_gb(summary: dict, freeze_frac: float, ckpt: bool,
                       batch: int, seqlen: int,
                       optimizer_kind: str = "bnb_adam8bit",
                       act_scale: float = 1.0) -> dict:
    """Peak-memory breakdown for one config, in GB. The activation term is
    per-layer-per-token bytes × layers-in-backward × tokens, with full
    checkpointing storing roughly one layer plus the boundary states."""
    dt = summary["dtype_bytes"]
    weights = summary["n_params"] * dt / 1024**3
    n_train = summary["n_params"] * freeze_frac
    grads = n_train * dt / 1024**3
    state_bytes = {"bnb_adam8bit": 2.0, "torch_adamw": 8.0}.get(optimizer_kind, 8.0)
    optim = n_train * state_bytes / 1024**3

    # raw activation bytes per token per layer: attention (qkv + out ≈ 4h)
    # + mlp (gate/up/act ≈ 2·intermediate) + norms/residual ≈ hidden
    per_token_layer = (5 * summary["hidden"] + 2 * summary["intermediate"]) * dt
    layers_in_backward = 1 if ckpt else summary["n_layers"]
    # with checkpointing the boundary states still scale with tokens
    acts_raw = per_token_layer * layers_in_backward * batch * seqlen / 1024**3
    if ckpt:
        acts_raw += 2 * summary["hidden"] * dt * batch * seqlen / 1024**3
    acts = acts_raw * act_scale

    total = weights + grads + optim + acts
    return {"weights_gb": weights, "grads_gb": grads, "optim_gb": optim,
            "acts_gb": acts, "total_gb": total}


def calibrate_act_scale(summary: dict, measured_gb: float, freeze_frac: float,
                        ckpt: bool, batch: int, seqlen: int,
                        optimizer_kind: str = "bnb_adam8bit") -> float:
    """Fit the activation scale from one real measurement: the measured peak
    minus the fixed terms is the activation term, so the scale is the ratio."""
    base = estimate_memory_gb(summary, freeze_frac, ckpt, batch, seqlen,
                              optimizer_kind, act_scale=1.0)
    fixed = base["weights_gb"] + base["grads_gb"] + base["optim_gb"]
    raw_acts = base["acts_gb"]
    if raw_acts <= 0:
        return 1.0
    return max(0.05, (measured_gb - fixed) / raw_acts)


def recommend(summary: dict, budget_gb: float, freeze_fracs: list[float],
              ckpt_flags: list[int], batch: int, seqlen: int,
              optimizer_kind: str = "bnb_adam8bit",
              act_scale: float = 1.0) -> list[dict]:
    """Dry-run ranking: predicted memory for every config, feasible ones
    sorted by predicted activation cost (proxy for step time) ascending."""
    rows = []
    for frac in freeze_fracs:
        for ckpt in ckpt_flags:
            est = estimate_memory_gb(summary, frac, ckpt, batch, seqlen,
                                     optimizer_kind, act_scale)
            rows.append({"freeze_frac": frac, "ckpt": ckpt, "batch": batch,
                         "feasible": est["total_gb"] <= budget_gb, **est})
    rows.sort(key=lambda r: (not r["feasible"], r["acts_gb"]))
    return rows


# ── search core (device-agnostic, driven by a measure callable) ──────────────
#
# measure(cfg) -> dict with keys:
#   feasible   : bool          — did a training step complete without OOM?
#   peak_gb    : float | None  — allocator peak for that step
#   tok_s      : float | None  — throughput at that batch
#   step_ms    : float | None


def probe_max_batch(measure, cfg: dict, start: int, max_batch: int) -> int:
    """Largest batch that stays feasible: exponential ramp then binary search.
    Batch memory is monotone in batch size on allocator-accounted devices."""
    cfg = {**cfg, "batch": start}
    if not measure(cfg)["feasible"]:
        return 0
    lo, hi = start, None
    batch = start
    while hi is None and batch < max_batch:
        batch = min(batch * 2, max_batch)
        res = measure({**cfg, "batch": batch})
        if res["feasible"] and (res["peak_gb"] is None
                                or res["peak_gb"] <= cfg["budget_gb"]):
            lo = batch
        else:
            hi = batch
    while hi is not None and lo + 1 < hi:
        mid = (lo + hi) // 2
        res = measure({**cfg, "batch": mid})
        if res["feasible"] and (res["peak_gb"] is None
                                or res["peak_gb"] <= cfg["budget_gb"]):
            lo = mid
        else:
            hi = mid
    return lo


def autotune_search(measure, freeze_fracs: list[float], ckpt_flags: list[int],
                    budget_gb: float, start_batch: int = 1,
                    max_batch: int = 64) -> list[dict]:
    """Search (freeze x ckpt) for the best-throughput feasible config.
    Returns rows sorted by tok/s desc; each row carries the winning batch."""
    results = []
    for frac in freeze_fracs:
        for ckpt in ckpt_flags:
            cfg = {"freeze_frac": frac, "ckpt": ckpt,
                   "budget_gb": budget_gb, "seqlen": measure.seqlen}
            probe = {**cfg, "batch": start_batch}
            if not measure(probe)["feasible"]:
                log(f"freeze={frac:.2f} ckpt={ckpt}: infeasible even at "
                    f"batch={start_batch} — skipped")
                results.append({**cfg, "batch": 0, "feasible": False,
                                "peak_gb": None, "tok_s": None, "step_ms": None})
                continue
            batch = probe_max_batch(measure, cfg, start_batch, max_batch)
            res = measure({**cfg, "batch": batch})
            results.append({**cfg, "batch": batch, "feasible": True,
                            "peak_gb": res["peak_gb"], "tok_s": res["tok_s"],
                            "step_ms": res["step_ms"]})
            log(f"freeze={frac:.2f} ckpt={ckpt}: batch={batch}  "
                f"tok/s={res['tok_s'] or 0:,.0f}  "
                f"peak={res['peak_gb'] if res['peak_gb'] is None else format(res['peak_gb'], '.1f') + 'GB'}")
    results.sort(key=lambda r: r["tok_s"] if r["tok_s"] is not None else -1,
                 reverse=True)
    return results


def format_table(results: list[dict]) -> str:
    header = (f"{'freeze':>7} {'ckpt':>5} {'batch':>6} {'tok/s':>10} "
              f"{'peak_VRAM':>12} {'step_ms':>9}")
    lines = [header, "-" * len(header)]
    for r in results:
        if not r["feasible"]:
            lines.append(f"{r['freeze_frac']:>7.2f} {r['ckpt']:>5} {'-':>6} "
                         f"{'OOM':>10} {'-':>12} {'-':>9}")
            continue
        best = " <- best" if r is results[0] else ""
        vram = (f"{r['peak_gb']:.1f} GB" if r["peak_gb"] is not None else "N/A")
        tok = (f"{r['tok_s']:>10,.0f}" if r["tok_s"] is not None
               else f"{'-':>10}")
        step = (f"{r['step_ms']:>9.1f}" if r["step_ms"] is not None
                else f"{'-':>9}")
        lines.append(f"{r['freeze_frac']:>7.2f} {r['ckpt']:>5} {r['batch']:>6} "
                     f"{tok} {vram:>12} {step}{best}")
    return "\n".join(lines)


# ── self-test: the search logic against a synthetic measurer ─────────────────

def self_test():
    print("[selftest] freeze_window_for: fraction -> last-fraction window")
    assert freeze_window_for(1.0, 10) == (0, 10)
    assert freeze_window_for(0.5, 10) == (5, 10)
    assert freeze_window_for(0.3, 10) == (7, 10)
    assert freeze_window_for(0.05, 10) == (9, 10)
    print("  OK")

    print("[selftest] probe_max_batch: exponential ramp + binary search")
    calls = []

    def measurer(cfg):
        # memory model: peak = 2 GB * batch + 8 GB (frozen weights); budget 40
        calls.append(cfg["batch"])
        peak = 8.0 + 2.0 * cfg["batch"]
        return {"feasible": peak <= cfg["budget_gb"] + 0.5, "peak_gb": peak,
                "tok_s": 1000.0 * cfg["batch"] if peak <= 40 else None,
                "step_ms": 100.0}

    class M:
        seqlen = 2048
        __call__ = staticmethod(measurer)

    batch = probe_max_batch(M(), {"budget_gb": 40, "seqlen": 2048}, 1, 64)
    assert batch == 16, batch  # 8 + 2*16 = 40 fits; 32 does not
    print(f"  OK (max feasible batch = {batch})")

    print("[selftest] autotune_search: OOM rows pruned, best ranked first")
    def measurer2(cfg):
        # freezing more layers = less trainable = less memory + faster steps;
        # ckpt=0 carries a fixed activation cost that OOMs the tight configs
        # even at batch=1
        mem = 30.0 - 8.0 * cfg["freeze_frac"] + 1.2 * cfg["batch"] \
            + (8.0 if cfg["ckpt"] == 0 else 0.0)
        feasible = mem <= cfg["budget_gb"]
        return {"feasible": feasible, "peak_gb": mem if feasible else None,
                "tok_s": (500.0 + 200.0 * cfg["freeze_frac"]
                          + (50.0 if cfg["ckpt"] == 0 else 0.0)) * cfg["batch"]
                         if feasible else None,
                "step_ms": 90.0}

    class M2:
        seqlen = 2048
        __call__ = staticmethod(measurer2)

    results = autotune_search(M2(), [0.3, 0.7, 1.0], [0, 1], budget_gb=32.0,
                              max_batch=32)
    assert results[0]["feasible"], "best row must be feasible"
    toks = [r["tok_s"] for r in results if r["feasible"]]
    assert toks == sorted(toks, reverse=True), "rows must be tok/s-sorted"
    assert any(not r["feasible"] for r in results), "some configs must OOM here"
    assert all(r["tok_s"] is None for r in results if not r["feasible"])
    print(f"  OK ({len(results)} configs searched, "
          f"{sum(1 for r in results if not r['feasible'])} OOM)")

    print("[selftest] format_table: best marker + OOM rows")
    table = format_table(results)
    assert "<- best" in table and "OOM" in table
    print("  OK")

    print("[selftest] analytical model: 7B bf16 hand-pinned")
    summary = {"n_params": 7_000_000_000, "n_layers": 32, "hidden": 4096,
               "intermediate": 11008, "dtype_bytes": 2}
    est = estimate_memory_gb(summary, freeze_frac=1.0, ckpt=False,
                             batch=1, seqlen=2048, optimizer_kind="bnb_adam8bit")
    assert abs(est["weights_gb"] - 7e9 * 2 / 1024**3) < 0.1, est
    assert abs(est["grads_gb"] - est["weights_gb"]) < 0.1
    # bnb 8-bit adam: two 1-byte moments = 2 bytes/param, same as bf16
    # weights at frac=1.0
    assert abs(est["optim_gb"] - est["weights_gb"]) < 0.1
    # a 30% window: grads + optim scale with the fraction, weights don't
    est30 = estimate_memory_gb(summary, freeze_frac=0.3, ckpt=False,
                               batch=1, seqlen=2048,
                               optimizer_kind="bnb_adam8bit")
    assert abs(est30["grads_gb"] - 0.3 * est["grads_gb"]) < 0.1
    assert abs(est30["weights_gb"] - est["weights_gb"]) < 0.1
    # checkpointing collapses the activation term toward the 1-layer floor
    est_ck = estimate_memory_gb(summary, freeze_frac=1.0, ckpt=True,
                                batch=8, seqlen=2048,
                                optimizer_kind="bnb_adam8bit")
    est_nock = estimate_memory_gb(summary, freeze_frac=1.0, ckpt=False,
                                  batch=8, seqlen=2048,
                                  optimizer_kind="bnb_adam8bit")
    assert est_ck["acts_gb"] < est_nock["acts_gb"] / 4
    print(f"  OK (7B bf16 b=1 s=2048: weights {est['weights_gb']:.1f} + "
          f"grads {est['grads_gb']:.1f} + optim {est['optim_gb']:.1f} + "
          f"acts {est['acts_gb']:.1f} = {est['total_gb']:.1f} GB)")

    print("[selftest] calibration: one measurement fits the activation scale")
    true_scale = 2.5
    measured = est_nock["total_gb"] + (true_scale - 1.0) * est_nock["acts_gb"]
    fitted = calibrate_act_scale(summary, measured, freeze_frac=1.0,
                                 ckpt=False, batch=8, seqlen=2048)
    assert abs(fitted - true_scale) < 1e-9, (fitted, true_scale)
    # the calibrated estimate reproduces the measurement exactly
    est_cal = estimate_memory_gb(summary, freeze_frac=1.0, ckpt=False,
                                 batch=8, seqlen=2048, act_scale=fitted)
    assert abs(est_cal["total_gb"] - measured) < 1e-9
    print(f"  OK (scale {fitted:.2f} reproduces the measurement)")

    print("[selftest] recommend: feasible ranked before infeasible, acts ascending")
    recs = recommend(summary, budget_gb=est_nock["total_gb"] - 1.0,
                     freeze_fracs=[1.0, 0.3], ckpt_flags=[0, 1],
                     batch=8, seqlen=2048)
    feas = [r for r in recs if r["feasible"]]
    infeas = [r for r in recs if not r["feasible"]]
    assert feas and infeas, "a budget between the ckpt and no-ckpt peaks must split them"
    acts = [r["acts_gb"] for r in feas]
    assert acts == sorted(acts)
    print(f"  OK ({len(feas)} feasible / {len(infeas)} over budget)")

    print("[selftest] all pass")


# ── real mode ────────────────────────────────────────────────────────────────

def make_real_measurer(model_path: str, budget_gb: float, seqlen: int,
                       dtype: str, warmup: int, steps: int, gfx_override: str,
                       hip_alloc_conf: str):
    """The real measurer: loads the model per config (freeze/checkpoint state
    is safest re-initialized), runs the trainer's step loop, catches OOM."""
    from backends import autodetect_backend, get_backend, BackendDevice
    from runtime import DTYPE_MAP, resolve_dtype

    backend = get_backend(None) if False else autodetect_backend()
    if backend.name == "rocm":
        from rocm_env import setup_rocm_env
        setup_rocm_env(override=gfx_override, hip_alloc_conf=hip_alloc_conf)

    dev = BackendDevice(backend=backend)
    if not dev.backend.is_available():
        raise SystemExit("ERROR: no compute device visible — autotune needs a device.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train_cpt import apply_window_freeze, find_decoder_layers

    torch_dtype = DTYPE_MAP[resolve_dtype(dev, dtype)]
    has_peak = dev.backend.name in ("rocm", "cuda")

    def measure(cfg: dict) -> dict:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=torch_dtype, trust_remote_code=True
            ).to(dev.torch_device)
            tokenizer = AutoTokenizer.from_pretrained(model_path,
                                                      trust_remote_code=True)
            model.train()
            model.config.use_cache = False

            layers = find_decoder_layers(model)
            start, end = freeze_window_for(cfg["freeze_frac"], len(layers))
            apply_window_freeze(model, start, end)
            if cfg["ckpt"]:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})

            from bnb_optimizer import build_optimizer
            optimizer, _ = build_optimizer(model.parameters(), lr=1e-5)

            vocab = tokenizer.vocab_size or len(tokenizer) or 1
            ids = torch.randint(0, vocab,
                                (cfg["batch"], seqlen), device=dev.torch_device)
            labels = ids.clone()
            attn = torch.ones_like(ids)

            for _ in range(warmup):
                out = model(input_ids=ids, labels=labels, attention_mask=attn)
                optimizer.zero_grad(set_to_none=True)
                out.loss.backward()
                optimizer.step()
            dev.synchronize()
            dev.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(steps):
                out = model(input_ids=ids, labels=labels, attention_mask=attn)
                optimizer.zero_grad(set_to_none=True)
                out.loss.backward()
                optimizer.step()
            dev.synchronize()
            elapsed = time.perf_counter() - t0

            peak_gb = (dev.max_memory_allocated() / 1024**3) if has_peak else None
            tps = cfg["batch"] * seqlen * steps / elapsed
            step_ms = elapsed / steps * 1000

            del model, optimizer, out
            if dev.backend.name == "rocm" or dev.backend.name == "cuda":
                torch.cuda.empty_cache()

            fits = (peak_gb is None) or (peak_gb <= budget_gb)
            return {"feasible": fits, "peak_gb": peak_gb,
                    "tok_s": tps if fits else None,
                    "step_ms": step_ms if fits else None}
        except torch.OutOfMemoryError:
            if dev.backend.name in ("rocm", "cuda"):
                torch.cuda.empty_cache()
            return {"feasible": False, "peak_gb": None, "tok_s": None,
                    "step_ms": None}

    measure.seqlen = seqlen
    return measure


def main():
    ap = argparse.ArgumentParser(
        description="memory-budget autotuner for full-parameter fine-tuning")
    ap.add_argument("--model", help="checkpoint path (required unless --selftest)")
    ap.add_argument("--budget-gb", type=float, default=None,
                    help="VRAM budget the config must fit")
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--dtype", default="bf16",
                    help="bf16 | fp16 | fp8 (fp8 needs torchao + device support)")
    ap.add_argument("--freeze-windows", default="0.3,0.5,0.7,1.0",
                    help="comma-separated trainable fractions of decoder layers")
    ap.add_argument("--ckpt", default="0,1",
                    help="gradient-checkpointing variants to try: 0,1")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--start-batch", type=int, default=1)
    ap.add_argument("--gfx", default=None, help="override gfx target (rocm)")
    ap.add_argument("--hip-alloc-conf", default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="predict memory from the config alone (no weights "
                         "loaded) and rank the configs — no gpu touched")
    ap.add_argument("--calibrate-gb", type=float, default=None,
                    help="a real measured peak (e.g. from a prior autotune "
                         "run) to fit the activation scale before ranking")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        self_test()
        return

    if not args.model or not args.budget_gb:
        ap.error("--model and --budget-gb are required (or use --selftest)")

    freeze_fracs = parse_freeze_windows(args.freeze_windows)
    ckpt_flags = [int(c) for c in args.ckpt.split(",")]

    if args.dry_run:
        summary = config_only_summary(args.model)
        tag = "config-derived (approximate param count)" if summary.get("approx") \
            else "measured"
        n_params = summary["n_params"]
        params_str = (f"{n_params/1e9:.2f}B" if n_params >= 1e9
                      else f"{n_params/1e6:.1f}M" if n_params >= 1e6
                      else f"{n_params/1e3:.0f}K")
        log(f"model summary ({tag}): {params_str} params, "
            f"{summary['n_layers']} layers, hidden {summary['hidden']}, "
            f"intermediate {summary['intermediate']}")
        act_scale = 1.0
        if args.calibrate_gb:
            act_scale = calibrate_act_scale(summary, args.calibrate_gb,
                                            freeze_fracs[-1], 0, 1, args.seqlen)
            log(f"activation scale fitted from measured peak: {act_scale:.2f}")
        batch = min(args.start_batch * 8, args.max_batch)
        recs = recommend(summary, args.budget_gb, freeze_fracs, ckpt_flags,
                         batch, args.seqlen, act_scale=act_scale)
        print()
        print(format_table([{**r, "peak_gb": r["total_gb"],
                             "tok_s": None, "step_ms": None} for r in recs]))
        best = next((r for r in recs if r["feasible"]), None)
        if best:
            est = estimate_memory_gb(summary, best["freeze_frac"], best["ckpt"],
                                     batch, args.seqlen, act_scale=act_scale)
            log(f"predicted best: freeze={best['freeze_frac']:.2f} "
                f"ckpt={best['ckpt']} batch={batch} -> "
                f"{est['total_gb']:.1f} GB predicted (budget {args.budget_gb}GB)")
        else:
            log("no config fits the budget at this batch/seqlen — lower "
                "seqlen or raise the budget")
        return

    log(f"budget: {args.budget_gb}GB  seqlen: {args.seqlen}  "
        f"freeze windows: {freeze_fracs}  ckpt: {ckpt_flags}")

    freeze_fracs = parse_freeze_windows(args.freeze_windows)
    ckpt_flags = [int(c) for c in args.ckpt.split(",")]

    log(f"budget: {args.budget_gb}GB  seqlen: {args.seqlen}  "
        f"freeze windows: {freeze_fracs}  ckpt: {ckpt_flags}")
    measure = make_real_measurer(args.model, args.budget_gb, args.seqlen,
                                 args.dtype, args.warmup, args.steps,
                                 args.gfx, args.hip_alloc_conf)
    measure.seqlen = args.seqlen
    results = autotune_search(measure, freeze_fracs, ckpt_flags,
                              args.budget_gb, args.start_batch, args.max_batch)
    print()
    print(format_table(results))
    if results and results[0]["feasible"]:
        b = results[0]
        log(f"best: freeze={b['freeze_frac']:.2f} ckpt={b['ckpt']} "
            f"batch={b['batch']} -> {b['tok_s']:,.0f} tok/s")


if __name__ == "__main__":
    main()
