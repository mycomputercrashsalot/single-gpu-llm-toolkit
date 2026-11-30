#!/usr/bin/env python3
"""mtp_spec.py — speculative decoding using the model's own MTP head.

The checkpoint's MTP chain (model.mtp_layers, the DeepSeek-V3-style head
that mtp_head.py builds and modeling_custom.py runs in training) predicts
several tokens ahead from the trunk's hidden state at ONE position: depth
i's output at position t predicts the token at t+i+1 (see
models/mtp.py::shift_labels). That is exactly a drafter for speculative
decoding — no separate draft model, no extra weights to serve.

Algorithm (greedy, verify-gated):

  keep a pending token (the trunk's own argmax, already computed),
  draft k proposals from the MTP chain anchored at the last fed
  position, then run ONE trunk forward over [pending, d_1..d_k] and
  accept the longest prefix of drafts that match the trunk's argmax at
  their positions. The first mismatch position contributes the trunk's
  own token as the correction. Every emitted token is either the
  trunk's argmax or a draft that equaled it, so greedy output is
  token-for-token identical to plain greedy decoding — the MTP head can
  only change SPEED, never the result.

Draft quality note: v1 evaluates the chain statelessly — each depth's
block attends only to the current position (no cross-cycle KV). Drafts
are weaker than a fully cached chain, but the verify gate keeps the
output exact either way; accept-rate stats are printed so the tradeoff
is visible.

Usage:
    python3 mtp_spec.py --model ./checkpoints/model_with_mtp \
        --prompt "hello" --max-new-tokens 200 --mtp-k 4

Self-test (CPU, tiny GPT-2 with random MTP weights — proves greedy
exactness, not speed):
    python3 mtp_spec.py --selftest
"""

import argparse
import sys


def log(msg: str):
    print(f"[mtp_spec] {msg}", flush=True)


# ── module resolvers (family variance lives here, not in the loop) ─────────

def resolve_mtp(model):
    """Return (list_of_MTP_modules, shared_final_norm_or_None).

    modeling_custom attaches the chain as model.model.mtp_layers (its
    CustomForCausalLM) — but a bare family model (GPT-2's .transformer,
    Llama's .model) may carry it too if a caller attached it manually.
    Returns (None, None) when the model has no MTP head.
    """
    candidates = [
        getattr(model, "mtp_layers", None),
        getattr(getattr(model, "model", None), "mtp_layers", None),
        getattr(getattr(model, "transformer", None), "mtp_layers", None),
    ]
    mods = next((c for c in candidates if c is not None), None)
    if mods is None:
        return None, None
    norm = getattr(mods, "norm", None)
    # nn.ModuleList.__iter__ yields _modules.values(), which includes any
    # attribute registered on it — modeling_custom hangs the shared final
    # norm there (`mtp_layers.norm`), so it must not count as a depth.
    # Keep only the integer-keyed list entries.
    inner = getattr(mods, "_modules", None)
    if inner is not None:
        # dict insertion order is '0','1',… then any setattr'd extras
        mods = [v for k, v in inner.items() if k.isdigit()]
    else:
        mods = list(mods)
    return mods, norm


def resolve_embed(model):
    """The token-embedding module (Llama/Gemma embed_tokens, GPT-2 wte)."""
    for holder in (getattr(model, "model", None), getattr(model, "transformer", None), model):
        for name in ("embed_tokens", "wte", "word_embeddings", "embed_in"):
            m = getattr(holder, name, None)
            if m is not None:
                return m
    raise ValueError("cannot find the token-embedding module on this model")


def resolve_lm_head(model):
    m = getattr(model, "lm_head", None)
    if m is None:
        raise ValueError("cannot find lm_head on this model")
    return m


# ── the loop ────────────────────────────────────────────────────────────────

def spec_generate_cycles(model, input_ids, max_new_tokens, k=None):
    """Generator: run spec-decode cycles, yielding (emitted, stats) per cycle.

    `emitted` is the list of new tokens this cycle proved (the accepted
    drafts plus the correction; the bootstrap pending comes out as the
    first yield). `stats` is one live dict mutated in place — read it
    after the generator is exhausted. Every invariant of the loop is
    documented inline; spec_generate() and spec_generate_stream() are
    both thin consumers of this.
    """
    import torch

    mtp, _norm = resolve_mtp(model)
    if mtp is None:
        raise ValueError(
            "this model has no MTP head (model.mtp_layers) — spec decoding "
            "needs a checkpoint built by mtp_head.py / modeling_custom.py")
    depths = len(mtp)
    k = min(k if k else depths, depths)
    if k < 1:
        raise ValueError("k must be >= 1")
    embed = resolve_embed(model)
    lm_head = resolve_lm_head(model)

    stats = {"cycles": 0, "drafted": 0, "accepted": 0, "emitted": 0,
             "depths": depths, "k": k}

    with torch.no_grad():
        # ── prefill: trunk over the prompt; everything anchors here
        out = model(input_ids=input_ids, use_cache=True,
                    output_hidden_states=True, return_dict=True)
        cache = out.past_key_values
        L = input_ids.shape[1]        # cache length == accepted prefix length
        pending = out.logits[:, -1, :].argmax(dim=-1)      # token for position L
        h_anchor = out.hidden_states[-1][:, -1:, :]        # [1,1,H] at position L-1
        last_anchor_tok = input_ids[:, -1:]                 # token at position L-1

        # the first pending is the only token no previous cycle emitted
        stats["emitted"] = 1
        yield [pending.item()], stats

        while stats["emitted"] < max_new_tokens:
            # ── draft: the chain at anchor position L-1. Depth module j's
            # output predicts shift j+1 (models/mtp.py::shift_labels), so
            # module j at the anchor proposes x_{L+j}: module 0 proposes x_L
            # (already known — pending), module 1..k-1 propose x_{L+1}..x_{L+k}.
            # Every depth pairs with the SAME anchor embedding (the token at
            # L-1), matching the training-time pairing in modeling_custom.
            drafts = []
            depth_h = h_anchor
            anchor_emb = embed(last_anchor_tok)             # [1,1,H]
            for i in range(1, k + 1):
                depth_h, _kv = mtp[i - 1](depth_h, anchor_emb)
                logits_i = lm_head(depth_h)                 # [1,1,V]
                drafts.append(logits_i[:, -1, :].argmax(dim=-1))

            # ── verify: one trunk forward over [pending, d_1..d_k]
            feed = torch.cat([pending.unsqueeze(0)]
                             + [d.unsqueeze(0) for d in drafts], dim=1)
            out = model(input_ids=feed, past_key_values=cache, use_cache=True,
                        output_hidden_states=True, return_dict=True)
            # fed position j holds the token at position L+j; its logits are
            # the distribution for x_{L+j+1}. t_1 comes from feeding pending;
            # t_{j+1} from feeding d_j.
            verify_argmax = out.logits[:, :, :].argmax(dim=-1)  # [1, k+1]

            m = 0
            while m < k and drafts[m].item() == verify_argmax[0, m].item():
                m += 1
            correction = verify_argmax[0, m:m + 1]          # t_{m+1}, always exists

            # ── emit: d_1..d_m + correction (m+1 tokens). the pending itself
            # was already emitted — by the previous cycle's correction (or by
            # the prefill bootstrap for the first one).
            emitted = [d.item() for d in drafts[:m]] + [correction.item()]
            stats["cycles"] += 1
            stats["drafted"] += k
            stats["accepted"] += m
            stats["emitted"] += len(emitted)
            yield emitted, stats

            # ── roll state forward
            # the cache now holds 0..L+k (it was fed pending + all k drafts).
            # accepted-and-fed: through position L+m (pending at L, d_1..d_m
            # at L+1..L+m) — crop the rejected tail. The correction sits at
            # position L+m+1: it is accepted but NOT fed, so it becomes the
            # new pending. the new anchor is the last fed position L+m:
            # hidden from fed index m, token = feed[:, m].
            new_L = L + m + 1
            cache.crop(new_L)
            pending = correction
            h_anchor = out.hidden_states[-1][:, m:m + 1, :]
            last_anchor_tok = feed[:, m:m + 1]
            L = new_L


def spec_generate(model, input_ids, max_new_tokens, k=None, verbose=False):
    """Greedy speculative decoding. Returns (generated_ids, stats).

    generated_ids: 1-D LongTensor of at most max_new_tokens tokens,
    exactly what plain greedy decoding would emit.
    stats: dict with cycles, drafted, accepted, emitted (tokens).
    """
    import torch

    out_tokens = []
    stats = None
    for emitted, stats in spec_generate_cycles(model, input_ids, max_new_tokens, k):
        out_tokens.extend(emitted)
    if len(out_tokens) > max_new_tokens:
        out_tokens = out_tokens[:max_new_tokens]
        stats["emitted"] = max_new_tokens
    return torch.tensor(out_tokens, dtype=torch.long), stats


def spec_generate_stream(model, tokenizer, input_ids, max_new_tokens, k=None):
    """Yield decoded text fragments as spec cycles prove tokens.

    Same contract as serve.real_generate_stream / generate.stream_generate:
    a generator of str pieces that concatenate to the full completion.
    Decoding is a full-decode diff with a trailing replacement-character
    holdback, so a multi-byte sequence split across cycle boundaries is
    never emitted half-formed.
    """
    all_ids = []
    sent_upto = 0
    for emitted, _stats in spec_generate_cycles(model, input_ids,
                                                max_new_tokens, k):
        all_ids.extend(emitted[:max_new_tokens - len(all_ids)])
        text = tokenizer.decode(all_ids, skip_special_tokens=True)
        if text.endswith("\ufffd"):
            text = text[:-1]  # may resolve once more tokens arrive
        if len(text) > sent_upto:
            yield text[sent_upto:]
            sent_upto = len(text)


# ── selftest ────────────────────────────────────────────────────────────────

def _self_test():
    """Tiny GPT-2 + random MTP head on CPU. Proves greedy exactness:
    spec_generate's output must equal a plain greedy loop token-for-token,
    whatever the (here: random, terrible) draft quality."""
    import torch
    from transformers import GPT2LMHeadModel, GPT2Config
    from modeling_custom import _MTPModule, _MTPRMSNorm

    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=512, n_positions=128, n_embd=32, n_layer=2, n_head=4)
    model = GPT2LMHeadModel(cfg)
    model.eval()
    donor = model.transformer.h[-1]
    model.mtp_layers = torch.nn.ModuleList(
        [_MTPModule(cfg.n_embd, donor) for _ in range(3)])
    model.mtp_layers.norm = _MTPRMSNorm(cfg.n_embd)

    prompt = torch.randint(0, 512, (1, 16))
    max_new = 40

    # plain greedy reference
    with torch.no_grad():
        ref = model.generate(input_ids=prompt, max_new_tokens=max_new,
                             do_sample=False, num_beams=1)
    ref_new = ref[0, prompt.shape[1]:]

    for k in (1, 2, 3):
        got, stats = spec_generate(model, prompt, max_new, k=k)
        assert got.shape == ref_new.shape, (got.shape, ref_new.shape)
        assert got.tolist() == ref_new.tolist(), (
            f"k={k}: spec output diverged from greedy — "
            f"first diff at index {next(i for i, (a, b) in enumerate(zip(got.tolist(), ref_new.tolist())) if a != b)}")
        log(f"k={k}: exact match, {stats['emitted']} tokens in "
            f"{stats['cycles']} cycles, accept rate "
            f"{stats['accepted']}/{stats['drafted']}")
    log("selftest passed: spec output is token-for-token greedy-exact")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", help="checkpoint dir (needs model.mtp_layers weights)")
    ap.add_argument("--prompt", default="hello")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--mtp-k", type=int, default=None,
                    help="draft tokens per cycle (default: the head's full depth)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        _self_test()
        return
    if not args.model:
        ap.error("--model is required (or --selftest)")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        trust_remote_code=True).to(device).eval()
    mtp, _ = resolve_mtp(model)
    if mtp is None:
        log("ERROR: no mtp_layers on this model — build the head with mtp_head.py first")
        sys.exit(2)

    input_ids = tok(args.prompt, return_tensors="pt").input_ids.to(device)
    ids, stats = spec_generate(model, input_ids, args.max_new_tokens, k=args.mtp_k)
    print(tok.decode(ids, skip_special_tokens=True))
    ar = stats["accepted"] / max(stats["drafted"], 1)
    log(f"{stats['emitted']} tokens, {stats['cycles']} cycles, "
        f"accept rate {ar:.1%} — greedy-exact by construction")


if __name__ == "__main__":
    main()
