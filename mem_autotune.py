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
        lines.append(f"{r['freeze_frac']:>7.2f} {r['ckpt']:>5} {r['batch']:>6} "
                     f"{r['tok_s']:>10,.0f} {vram:>12} "
                     f"{r['step_ms']:>9.1f}{best}")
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
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        self_test()
        return

    if not args.model or not args.budget_gb:
        ap.error("--model and --budget-gb are required (or use --selftest)")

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
