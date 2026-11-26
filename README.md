# single-gpu-llm-toolkit

Twenty-two standalone tools (twenty Python, two shell) for adapting an LLM
checkpoint on a single AMD GPU under ROCm/PyTorch. No cluster and no
orchestration framework. Multi-GPU nodes work too, through `--ddp`/`--fsdp`
(torch.distributed), but the target is one card.

The pipeline runs from base checkpoint to trained model: shrink the
tokenizer, grow the model's width and depth, continue-pretrain or
fine-tune it, and survive the ways a single GPU fails mid-run. The
supporting tools cover the rest of the path: `preprocess_data.py` cleans
the data, `benchmark.py` compares configs before you commit to a long
run, `generate.py` and `serve.py` talk to the trained model,
`evaluate.py` measures perplexity, and the three `export_*.py` tools
convert a checkpoint to GGUF/ONNX/safetensors.

Every tool runs on its own; use the whole pipeline or just the piece that
solves your problem. The canonical order, if you use them together:

```
[preprocess_data.py] → prune_vocab.py → prune_embeddings_torch.py → expand_model.py → [mtp_head.py] → train_cpt.py / train_sft.py → [generate.py]
```

Everything in brackets, and every step before training, is optional.
Training against an unmodified base checkpoint with raw JSONL is a normal
way to use `train_cpt.py` alone. `benchmark.py` sits outside the chain:
run it against any checkpoint, at any point, to measure a config.

Training is full-parameter only. No LoRA, no adapters. On a card that
cannot hold gradients and optimizer state for the whole model, `--start`
and `--end` freeze everything outside a layer window, so a smaller card
trains a real slice of the weights instead of a low-rank approximation.
Gradient checkpointing is on by default, and `bnb_optimizer.py` uses
8-bit Adam with an AdamW fallback. The same flags scale down to a 24GB
card and up to an 80GB one.

Nothing is pinned to the hardware it was built on. The training loop
never branches on device name or VRAM; batch size, sequence length, and
the layer window are plain CLI flags. `backends/rocm.py` and
`config/presets.py` do read the gfx arch and VRAM tier, but only to pick
defaults, never to block a run. This was built and run on an MI300X, and
nothing in it requires one.

When a run dies, `train_cpt.py` checkpoints every `--checkpoint-every`
steps (500 by default), and the write is atomic: the new checkpoint is
built in a temp directory and promoted with two `os.replace()` calls, so
a `kill -9` or host reset mid-write cannot corrupt the previous one. On
restart it picks up from `<save_dir>/training_state.pt` automatically; a
crash costs at most one checkpoint interval of work.

`catch_and_resume.sh` is the supervisor on top: it relaunches training
after any exit, up to a same-position retry cap so a broken config cannot
retry forever, and it rolls back to the best loss-tagged checkpoint on a
regression. `oom_guard.sh` is narrower. It watches system RAM and VRAM
and sends a clean SIGTERM before a hard OOM can take the driver down. It
does not relaunch anything itself. Run the two together and an unattended
run kills cleanly and comes back on its own.

Model-specific constants are CLI flags defaulting to the Gemma-4 layout
these tools were built against: embedding tensor key names, vocab_size
config paths, layer prefixes, sharding size, depth/width step sizes, GQA
head count. Submodule key suffixes come from a model-family registry
(`models/registry.py`), auto-detected from `config.json`'s `model_type`
before any tensor is touched and overridable with `--model-family`.
GPT-2 is supported end to end: its fused `c_attn` is a Conv1D with the
weight stored transposed, so width expansion pads the opposite axis,
biases grow in lockstep, and the GQA pass is skipped. That path is
verified against a real GPT-2 checkpoint (expand, clean
`from_pretrained` load, clean forward pass). Phi-3, Falcon, MPT, and
BLOOM also use fused-QKV naming but still need per-architecture code;
for now they fail with a clean `KeyError` on a missing tensor key rather
than doing the wrong thing silently.

Testing: every Python tool ships a `--selftest`. The transformation tools
that need real checkpoints are covered by pytest logic tests instead, and
the two shell scripts are covered by `tests/test_shell.py` with faked
`/proc/meminfo`, stubbed `rocm-smi`, and a fake `train_cpt.py`. See
[Testing](#testing).

## Table of Contents

- [Installation](#installation)
- [Quickstart](#quickstart)
- [Package layout](#package-layout)
- [Tools](#prune_vocabpy--shrink-a-tokenizer-you-dont-need-in-full)
  - [`prune_vocab.py`](#prune_vocabpy--shrink-a-tokenizer-you-dont-need-in-full)
  - [`prune_embeddings_torch.py`](#prune_embeddings_torchpy--apply-that-vocab-cut-to-the-actual-weights)
  - [`expand_model.py`](#expand_modelpy--grow-a-models-width-and-depth-without-retraining-from-scratch)
  - [`mtp_head.py`](#mtp_headpy--add-a-multi-token-prediction-head)
  - [`train_cpt.py`](#train_cptpy--continued-pretraining-single-gpu)
  - [`train_sft.py`](#train_sftpy--the-sft-only-name-for-train_cptpy)
  - [`catch_and_resume.sh`](#catch_and_resumesh--keep-a-single-gpu-run-alive-across-crashes)
  - [`preprocess_data.py`](#preprocess_datapy--dedup-filter-and-pack-training-data)
  - [`benchmark.py`](#benchmarkpy--measure-throughput-and-vram-across-configs)
  - [`generate.py`](#generatepy--streaming-inference-from-a-trained-checkpoint)
  - [`compress_model.py`](#compress_modelpy--quantize-any-model-int8int4fp8)
  - [`tensor_parallel.py`](#tensor_parallelpy--auto-detect-multi-gpu-run-with-pipeline-parallelism)
  - [`smart_hipify.py`](#smart_hipifypy--intelligent-cudahip-converter)
  - [Standalone utilities](#standalone-utilities)
  - [`rocm_env.py`](#rocm_envpy--amd-gpu-arch-detection--override)
  - [`pretokenize.py`](#pretokenizepy--offline-tokenization-cache)
  - [`serve.py`](#servepy--openai-compatible-inference-server)
  - [`evaluate.py`](#evaluatepy--batch-perplexity-evaluation)
  - [`rocprof_trace.py`](#rocprof_tracepy--amd-rocprof-profiling-wrapper)
  - [`vram_log.py`](#vram_logpy--vram-time-series-logger)
  - [Export tools](#export-tools)
- [Tips](#tips)
- [Troubleshooting](#troubleshooting)
- [Testing](#testing)
- [Requirements](#requirements)
- [Contributing](#contributing)
- [Design rationale](#design-rationale)
- [License](#license)

## Installation

**Option 1: Docker (recommended — bakes in all deps including ROCm torch):**

```bash
docker build -t single-gpu-llm-toolkit .
docker run --device /dev/kfd --device /dev/dri --group-add video \
           --shm-size 64G -v $(pwd):/work -w /work -it single-gpu-llm-toolkit \
           python3 train_cpt.py --model ... --save ...
```

**Option 2: pip (install ROCm torch first from [pytorch.org](https://pytorch.org/get-started/locally/), then the rest):**

```bash
pip install -r requirements.txt
```

`requirements.txt` lists tested-known-good versions. `torch` is NOT in it —
the ROCm build must come from AMD's index, not PyPI. Install it first.

**AMD consumer/older cards:** if your GPU's gfx arch isn't in the torch
wheel's compiled list (common on RDNA1/2, older cards), `train_cpt.py` calls
`rocm_env.py` automatically at startup to detect and set
`HSA_OVERRIDE_GFX_VERSION`. See [`rocm_env.py`](#rocm_envpy--amd-gpu-arch-detection--override)
below. You can also force it with `--gfx-override gfx1100`.

### Supported AMD hardware

This toolkit targets the full AMD ROCm lineup, not just MI300X. The
Legacy Instinct cards (MI50/MI60 = gfx906, MI100 = gfx908) are detected
and warned about loudly at startup — ROCm 7.x no longer ships prebuilt
compute libraries for them, so the failure would otherwise surface hours
into a run as an inscrutable `TensileLibrary file not found`. What still
works on those cards, what doesn't, and how to build the libraries from
source is in [`legacy-gpu-support.md`](legacy-gpu-support.md).

gfx-override auto-detection (`rocm_env.py`) handles the arch-mismatch case
that hits consumer cards most; the arch gates in `backends/rocm.py` advertise
fp8 / flash-attn only where ROCm actually has kernels. A `--preset` selects
sane batch / sequence-length / accumulation defaults for each class.

| gfx arch | Product | VRAM | bf16 | flash-attn | fp8 | Preset |
|----------|---------|------|------|------------|-----|--------|
| gfx900 | MI25 (Vega 20) | 16GB | ✗ | ✗ | ✗ | `mi25-16g` |
| gfx908 | MI100 | 32GB | ✓ | ✓ | ✗ | — |
| gfx90a | MI250 / MI250X (per GCD) | 64GB | ✓ | ✓ | ✗ | `mi250-64g` |
| gfx940 | MI300A (APU) | ~96GB | ✓ | ✓ | ✓ | `mi300x-80g` |
| gfx941 | MI325X | 192GB | ✓ | ✓ | ✓ | `mi300x-192g` |
| gfx942 | MI300X | 192GB | ✓ | ✓ | ✓ | `mi300x-192g` |
| gfx950 | MI350 | 288GB | ✓ | ✓ | ✓ | `mi300x-192g` |
| gfx1030/1031 | RX 6800 / 6900 (RDNA2) | 16GB | ✓ | ✓ | ✗ | `rx6800-16g` |
| gfx1032 | RX 6700 XT (RDNA2) | 12GB | ✓ | ✓ | ✗ | `rx6700xt-12g` |
| gfx1032 | RX 6600 (RDNA2) | 8GB | ✓ | ✓ | ✗ | `rx6600-8g` |
| gfx1100/1101/1102 | RX 7900 XTX / XT (RDNA3) | 24/20GB | ✓ | ✓ | ✗ | `rx7900xtx-24g` / `rx7900xt-20g` |
| gfx1102 | RX 7700 XT (RDNA3) | 12GB | ✓ | ✓ | ✗ | `rx7700xt-12g` |
| gfx1102 | RX 7600 (RDNA3) | 8GB | ✓ | ✓ | ✗ | `rx7600-8g` |
| gfx1200/1201 | RX 9070 XT (RDNA4) | 16GB | ✓ | ✓ | ✗ | `rx9070xt-16g` |
| gfx1103/115x | APU (Phoenix/Hawk Point) | shared | partial | ✗ | ✗ | `apu-2g` |
| gfx803 | Fiji / Polaris (pre-RDNA) | ≤8GB | ✗ | ✗ | ✗ | — |

Notes:
- **fp8** is gated to the CDNA3 MI300 family (`gfx940`/`gfx941`/`gfx942`/`gfx950`)
  only. Consumer RDNA cards (gfx1100, gfx1200) have no working native fp8 in
  current ROCm wheels — `--dtype fp8` falls back to bf16 with a warning there.
- **flash-attn** is gated to CDNA `gfx908+` and RDNA2+ `gfx1030+`. Older archs
  (gfx900/MI25, gfx803, gfx1010/RDNA1) have no flash-attn ROCm kernels.
- **bf16** on gfx900 (MI25) and gfx803 is not supported by the hardware; those
  presets use fp16 instead.
- Archs marked "✗" for a feature simply make the corresponding flag a no-op
  with a warning — they don't prevent the run.

## Quickstart

Verify your install and GPU detection in 30 seconds — no model or dataset
needed, every self-test is CPU-only:

```bash
python3 train_cpt.py --selftest && python3 generate.py --selftest && pytest tests/ -q
```

Your first real training run (CPT on a local JSONL cache):

```bash
python3 train_cpt.py --model ./checkpoints/base_expanded_15b \
    --cpt-cache ./cpt_cache/cache.jsonl --cpt \
    --save ./checkpoints/model_cpt_1 \
    --iters 1000 --batch 4 --lr 5e-7 --max-seq-len 2048
```

Then generate from the trained checkpoint:

```bash
python3 generate.py --model ./checkpoints/model_cpt_1 \
    --flash-attn --dtype bf16
```

## Package layout

The repo ships four importable packages alongside the CLI tools:

| Package | Purpose | Used by |
|---|---|---|
| `backends/` | Device abstraction (ROCm, CPU). Maps `torch.cuda` namespace, arch detection, capability gates (fp8, flash-attn, bf16). | benchmark, compress_model, generate, serve, tensor_parallel |
| `models/` | Model-family registry (Llama, Gemma, Phi3, Falcon, GPT-2, etc.). Maps architecture-specific tensor suffixes and config layouts. | expand_model, mtp_head, tests |
| `runtime/` | Runtime capability probing. Runs a tiny `torch._scaled_mm` / `flash_attn_func` to verify fp8/flash-attn actually work, not just that the import succeeded. | benchmark, compress_model, generate, serve, tensor_parallel |
| `config/` | Recipe/preset system. TOML/YAML recipe files + hardware presets (mi300x-80g, rx7900-24g, etc.). | generate, mtp_head, models |

## `prune_vocab.py` — shrink a tokenizer you don't need in full

A Gemma-4 tokenizer ships vocabulary for scripts you may never see — CJK,
Cyrillic, Arabic, Devanagari, Mongolian, a long tail of accented Latin. If
your use case doesn't need all of that, `prune_vocab.py` drops those entries
by a character-script heuristic, remaps every surviving token to a
contiguous new ID space, and filters the BPE merge table to match. That
part — the classification and the vocab/merge surgery — only ever looks at
token strings and `tokenizer.json`; there's nothing Gemma-specific in it, so
it runs the same way against any tokenizer.

The `config.json` side is where the model-family specifics live, and
they're flag-driven rather than hardcoded. Some Gemma-4 configs store
`vocab_size` in two places — a top-level field and a nested one — and
missing either one silently reverts the vocab size at load time; this
script fixes both by default (`--vocab-size-paths` if your own config nests
it somewhere else). A second, narrower fix renames
`model_type: "gemma4_unified"` to `"gemma4"` when a checkpoint's
`config.json` uses the older string but the installed `transformers`
registers `Gemma4Config` under the shorter name — it only fires on that
exact match, so it's a no-op against any other model family's config.
Useful on its own any time you want a smaller embedding table without
retraining the tokenizer from scratch.

```
python3 prune_vocab.py --src <base_checkpoint> --dst <pruned_checkpoint>
```

## `prune_embeddings_torch.py` — apply that vocab cut to the actual weights

Dropping tokenizer entries doesn't shrink anything until the model's actual
weights follow. This script takes the ID remap the tool above produces and
slices the embedding tensor down to match, handling both sharded (with an
`index.json`) and single-file checkpoints — it rewrites only the shard that
changed and copies the rest through untouched, rather than reserializing
weights it didn't need to touch. Which tensor gets sliced is a `--embed-key`
flag (defaults to the Gemma-4-family key,
`model.language_model.embed_tokens.weight`); everything past that lookup —
reading one named tensor out of the state dict, slicing its rows, writing
it back — is a plain key lookup and tensor slice with no architecture-specific
logic. Point `--embed-key` at whatever your own checkpoint's safetensors
header actually calls its embedding weight (e.g. plain
`model.embed_tokens.weight` on many non-Gemma architectures) and it works
the same way. Useful standalone any time you've already got a vocab remap
and just need the tensor surgery.

```
python3 prune_embeddings_torch.py --src <base_checkpoint> --dst <pruned_checkpoint>
```

## `expand_model.py` — grow a model's width and depth without retraining from scratch

The opposite problem: instead of shrinking a checkpoint, grow it. This
widens the MLP intermediate dimension and duplicates decoder layers to
increase parameter count from an existing checkpoint, and it uses two
different init strategies depending on what's actually being added. New
width columns get an **orthogonal-QR init**, because they need a real,
non-conflicting gradient signal from step one — zero-init would leave them
starved. Newly duplicated layers get **zero-init on their output
projections only**, which makes the insertion a true no-op: the layer runs
a real forward pass, but contributes nothing to the residual stream until
training turns it on.

There's also an optional GQA fix for full-attention layers that ship with a
single shared KV head and no separate `v_proj` at all — worth applying when
KV-cache size isn't your actual memory bottleneck, since the compression is
otherwise just trading away model quality for a saving you don't need.
Before rewriting anything, it checks the loaded checkpoint's real tensors —
does a `v_proj` key actually exist for these layers (it shouldn't, if the
fix applies), does `k_proj`'s real shape agree with what the config's
kv-head count claims, does the config even carry a resolvable `head_dim` at
all — and skips the pass cleanly with a specific reason logged if any check
fails, instead of running anyway and either crashing on a shape mismatch or
silently overwriting a real, already-trained V projection on an
architecture that has one. `--force-gqa-fix` overrides a failed layout
check for the case where you've verified by hand that the fix is still
correct; it does not override "there's no head_dim to compute a shape
from at all," which fails with a clear error instead of crashing deeper in
the tensor arithmetic.

Uses PyTorch + numpy + safetensors (no Apple-Silicon-only MLX dependency).
The width/depth expansion logic and the tensor-key *prefix* are both
parameterized. The tensor-key *suffixes*
(`gate_proj`/`up_proj`/`down_proj`, `q_proj`/`k_proj`/`v_proj`/`o_proj`) are
not parameterized because they're shared by most Llama-derived decoder
architectures already (see the intro above); on an architecture with
different suffixes (fused-QKV models like GPT-2, Phi-3, Falcon, MPT, BLOOM),
retargeting needs the submodule key edits noted in the module docstring, not
just a flag.

```
python3 expand_model.py --src <pruned_checkpoint> --dst <expanded_checkpoint>
```

**AMD-specific note:** it uses `numpy.linalg.qr`, not `torch.linalg.qr`, for
the orthogonal constructions — this ROCm PyTorch build has no LAPACK support
for CPU tensors, so `torch.linalg.qr` on CPU raises directly, not
approximately, not sometimes. Swap it if your build has working CPU-tensor
QR; this repo keeps numpy because it's what actually ran.

## `mtp_head.py` — add a Multi-Token-Prediction head

Standalone tool that appends real MTP modules to an expanded checkpoint,
following the **DeepSeek-V3 MTP pattern**: per depth, an RMSNorm + a
`2*hidden → hidden` projection (orthogonally initialized) + one transformer
block **cloned from the last real decoder layer** (real pretrained weights,
not fresh init) + a final RMSNorm. The weights are written as a safetensors
shard and merged into the checkpoint's index, and `config.json` is updated
with `mtp_depths` / `mtp_loss_weight` / `auto_map`.

**Modeling code:** `modeling_custom.py` (repo root) implements a complete
`CustomForCausalLM` that loads these weights with zero missing/unexpected keys
and runs the real MTP training loss: target shifting (each depth predicts
`input_ids` shifted by `depth+1`), weighted loss sum
(`base_loss + mtp_loss_weight * sum(per_depth_loss)`), and exposes
`mtp_logits`/`mtp_hidden_states` for inference. The MTP loss helpers
(`_shift_labels`, `_compute_mtp_total_loss`) are self-contained in the file
(so it works when copied alongside a checkpoint outside the repo root).
Copy it alongside the checkpoint `mtp_head.py` writes (config.json's
`auto_map` already points at it). It consumes the keys `mtp_head.py`
documents: `model.mtp_layers.{i}.enorm.weight`, `.eh_proj.weight`,
`.block.<suffix>`, `.lnorm.weight`, `model.mtp_layers.norm.weight` (the shared
final norm — note the key lives under `mtp_layers`, not a separate `mtp`
prefix). The base class is resolved at import time, trying `Gemma4ForCausalLM`
first (this repo's target), then Gemma3, Gemma2, Qwen2, Phi3, Llama.

```
python3 mtp_head.py --src <expanded_checkpoint> --dst <mtp_checkpoint>
```

## `train_cpt.py` — continued pretraining, single GPU

The CUDA/ROCm training loop, and the standalone entry point for training any
checkpoint — pruned, expanded, or neither. It handles layer-window
freeze/unfreeze (full-model training when VRAM allows, partial-layer
windowing when it doesn't), gradient checkpointing, an 8-bit-Adam-with-AdamW-
fallback optimizer, async local-disk checkpointing (opt-in via
`--async-checkpoint`, off by default), a local-JSONL data/cache mode, and a
clean SIGTERM-triggered checkpoint-and-exit.

```
python3 train_cpt.py --model <checkpoint> --data <jsonl_dir_or_file> --save <out_dir> --batch 1
```

Optimizer construction, async checkpoint writes, the optimizer-type resume
guard, and local-cache data streaming each live in their own standalone
module (see [Standalone utilities](#standalone-utilities) below);
`train_cpt.py` imports and calls them rather than duplicating the logic.

### AMD-specific optimizations

`train_cpt.py` supports several AMD-ROCm-specific optimizations, each behind
a CLI flag. `--flash-attn`, `--dtype fp8`, and `--compile` fall back to the
default path (bf16, eager, standard attention) if their dependency isn't
installed; `--ddp` and `--profile` are infrastructure flags that either run
or don't, based on whether you pass them. The relative speedups quoted below
for flash-attn/fp8/compile are the figures generally reported for these
techniques on modern accelerators — measuring the actual multiplier on your
own card and workload is what [`benchmark.py`](#benchmarkpy--measure-throughput-and-vram-across-configs)
is for:

- **`--flash-attn`** — Flash Attention 2. Reduces attention VRAM from
  `O(seqlen²)` to `O(seqlen)`, which is the mechanism that speeds up
  long-context training. On ROCm, upstream `flash-attn` does not build: use
  the ROCm fork ([github.com/ROCm/flash-attention](https://github.com/ROCm/flash-attention))
  or its wheels. On CUDA, upstream `pip install flash-attn
  --no-build-isolation` works. Falls back to standard attention with a
  warning if not installed; the run then prints which attention
  implementation actually resolved (`attention implementation: ...`).
- **`--pad-free`** — padding-free flattened batches for `--cpt` runs with
  FA2 live. Documents are concatenated into one `[1, total]` row with
  per-document `position_id` resets and **no** `attention_mask`, which is
  exactly the input transformers' FA2 varlen path needs: it derives
  `cu_seqlens` from the resets, so every document attends only to itself
  and no padding token is ever computed. This is what `--pack` wanted to
  be — `--pack` keeps `[B, T]` rows, which FA2 treats per-row, so
  documents bleed across boundaries inside each row. `--pad-free`
  refuses to start unless FA2 resolved live, because sdpa/eager on a
  flattened row would attend across everything. Document seams are
  label-masked (`-100` on each document's first token) so no
  cross-document next-token prediction is trained. The token budget per
  step is `batch × max-seq-len`, same as the padded equivalent.
- **`--no-liger`** — Disable Liger Kernel (on by default when installed).
  Liger provides fused RMSNorm + RoPE + SwiGLU + cross-entropy, avoiding the
  full `[B,T,V]` logits materialization (~1GB for a 15B model). This is a
  ~15-30% throughput win and a large peak-VRAM reduction. Soft-fails to stock
  kernels with a warning if `liger-kernel` isn't installed (`pip install
  liger-kernel`). Applied per model family (gemma, llama, qwen, mistral, phi).
- **`--dtype fp8`** — fp8 training via `torchao`'s `Float8Linear`
  (`float8_e4m3fn`). Native fp8 compute is available on the CDNA3 MI300
  family: `gfx940` (MI300A), `gfx941` (MI325X), `gfx942` (MI300X), and the
  upcoming `gfx950` (MI350). A runtime capability gate
  (`backends/rocm.py::supports_fp8`) checks the arch and gracefully falls back
  to bf16 with a warning on any card outside that set — including consumer
  Radeon (gfx1100 / RX 7900 XTX, gfx1200 / RX 9070 XT), which have no fp8
  units in current ROCm. So `--dtype fp8` is safe to pass on any AMD card; it
  just skips fp8 on unsupported hardware. Falls back to bf16 if `torchao` is
  missing.
- **`--compile`** — `torch.compile()` with ROCm's inductor backend for kernel
  fusion + graph optimization. First few steps are slower (compilation), then
  faster. Falls back to eager mode if compilation fails. With `--pack` (fixed
  sequence lengths), `dynamic=False` is used to avoid recompilation thrash;
  without `--pack`, dynamic shapes are enabled so variable-length inputs work.
- **`--compile-mode <mode>`** — selects the `torch.compile` mode: `default`,
  `reduce-overhead`, or `max-autotune` (default). `max-autotune` spends more
  time upfront autotuning but yields the best steady-state ROCm throughput;
  `reduce-overhead` is better for small models or short runs. Ignored unless
  `--compile` is set.
- **`--profile <dir>`** — `torch.profiler` trace (viewable in
  `chrome://tracing` or Perfetto) including ROCm/HIP kernel launches. For
  kernel-level profiling beyond torch.profiler, wrap the run with
  `rocprof --stats python3 train_cpt.py ...`.
- **`--hip-alloc-conf`** — sets `PYTORCH_HIP_ALLOC_CONF` (default
  `expandable_segments:True`) to prevent the caching allocator fragmentation
  that causes phantom OOMs on long runs. `expandable_segments` grows arena
  segments on demand — dramatically reduces the "20GB free but OOM on 2GB"
  failures on large-buffer workloads. Handled by `rocm_env.py` alongside the
  gfx override.
- **`--ddp`** — multi-GPU training via `torch.distributed` +
  `DistributedDataParallel`. Launch with `torchrun --nproc_per_node=N
  train_cpt.py --ddp ...`. Only rank 0 writes checkpoints/logs and runs
  held-out eval; all ranks participate in gradient all-reduce. Rank 0's
  checkpoint and eval calls unwrap the DDP wrapper before running (see
  `unwrap_ddp()`), so those rank-0-only forward passes never trigger a
  collective that other ranks would need to join. Developed and its logic
  verified on a single GPU plus a CPU-only multi-process
  `torch.distributed` harness (no real multi-GPU ROCm cluster in the loop);
  run your own convergence check the first time you point it at a real
  multi-GPU box.
- **`--fsdp`** — multi-GPU training via `FullyShardedDataParallel` (FSDP).
  Unlike `--ddp` (which replicates the full model on every GPU), FSDP
  **shards** params + grads + optimizer state across GPUs — so a model too
  large for one MI300X (e.g. a 27B+ model) can be trained across a node of
  them. FSDP also avoids the `find_unused_parameters=True` hazard that `--ddp`
  hits with windowed `--start`/`--end` freezing (FSDP handles frozen params
  natively). Launch with `torchrun --nproc_per_node=N train_cpt.py --fsdp
  ...`. Checkpoint saving gathers the full (unsharded) state dict to rank 0
  via `FSDP.state_dict_type(..., FULL_STATE_DICT)` before writing, so saved
  checkpoints are standard HF format and loadable on a single GPU. Use
  `--sharding-strategy` to control the shard granularity:
  - `full` (default, `FULL_SHARD`): shards params+grads+optimizer state.
    Maximum memory savings, most communication.
  - `shard-grad-op` (`SHARD_GRAD_OP`): shards grads+optimizer state only;
    params stay replicated. Less comm overhead, more memory.
  - `no-shard` (`NO_SHARD`): equivalent to DDP.
  
  Multi-node launch (FSDP or DDP):
  ```
  # Single-node, 8 GPUs:
  torchrun --nproc_per_node=8 train_cpt.py --fsdp --model ... --save ...

  # Multi-node (2 nodes x 8 GPUs each), using one node as rendezvous host.
  # --rdzv-id must be the SAME on all nodes so they find each other:
  # Node 0 (rendezvous host):
  torchrun --nnodes=2 --nproc_per_node=8 --rdzv-backend=c10d \
      --rdzv-endpoint=node0:29500 --rdzv-id=cpt-multinode \
      train_cpt.py --fsdp --model ... --save ...
  # Node 1 (identical command, same --rdzv-id and --rdzv-endpoint):
  torchrun --nnodes=2 --nproc_per_node=8 --rdzv-backend=c10d \
      --rdzv-endpoint=node0:29500 --rdzv-id=cpt-multinode \
      train_cpt.py --fsdp --model ... --save ...
  ```
  FSDP requires `use_reentrant=False` gradient checkpointing (set
  automatically when `--fsdp` is used); the reentrant variant is
  incompatible with FSDP's forward hooks. `--fsdp` and `--ddp` are mutually
  exclusive.
- **`--preset <name>`** — apply a hardware preset's defaults (batch /
  `max_seq_len` / `accum` / `dtype` / `compile` / `flash_attn`) for a device
  class, so you don't hand-tune per-card. See the
  [Supported AMD hardware](#supported-amd-hardware) table above for the full
  list (`cpu`, `rx6800-16g`, `rx7900xtx-24g`, `rx9070xt-16g`, `mi300x-80g`,
  `mi300x-192g`, `mi250-64g`, `mi25-16g`, `apu-2g`, ...). Explicit CLI flags
  always override the preset, so `--preset rx7900xtx-24g --batch 2` uses
  batch=2 and the preset's other defaults.
- **`--config <path>`** — load a TOML or YAML recipe file of overrides
  (applied under CLI flags, like `--preset`). Supports `extends =
  "other.toml"` inheritance. Useful for checked-in per-experiment configs.
- **`--accum N`** (alias `--gradient-accumulation-steps`) — accumulate
  gradients over `N` micro-batches of size `--batch` before each optimizer
  step, giving an effective batch size of `batch * accum` without the extra
  VRAM a literally-larger `--batch` would need. Each micro-batch's loss is
  divided by `N` before `backward()`, so the accumulated gradient matches
  what a real batch of size `batch * accum` would produce. Default `1` (no
  accumulation). Under `--ddp` or `--fsdp`, the non-final micro-batches run
  inside `model.no_sync()`, so only the last micro-batch's backward triggers
  the gradient sync (all-reduce for DDP, reduce-scatter+all-gather for FSDP)
  — `N` micro-batches cost one sync, not `N`.

These flags compose (`--fsdp --flash-attn --dtype fp8 --compile` on a
multi-GPU MI300X box); `benchmark.py` is the way to measure what that
combination actually gets you on your own hardware before committing a long
run to it.

## `train_sft.py` — the SFT-only name for `train_cpt.py`

`train_cpt.py` already does SFT. It's the default mode — omit `--cpt` and you get chat-template tokenization
with assistant-turn-only loss masking (`build_sft_example()`, described
above). So why does a second file exist? Purely so that scanning this
repo's file list — `ls`, a GitHub file browser, whatever — actually shows
both a CPT tool and an SFT tool without making someone open `train_cpt.py`
and read its docstring to learn the two are the same file behind a flag.
That's the entire job of `train_sft.py`: a thin wrapper that rewrites its
own argv into the equivalent `train_cpt.py` invocation and calls
`train_cpt.main()` directly — no second training loop, no second copy of
`build_sft_example()`, nothing that could drift out of sync with the real
implementation. It also refuses `--cpt` outright with a clear error rather
than silently accepting it, since accepting it would defeat the point of a
separately-named SFT entry point. Every other `train_cpt.py` flag —
checkpointing, DDP, flash-attn, compile, fp8, gfx override — passes through
unchanged.

```
python3 train_sft.py --model <checkpoint> --data <jsonl_dir_or_file> --save <out_dir> --batch 1
```

`train_sft.py --selftest` runs its own argv-rewrite/refusal logic first,
then delegates straight to `train_cpt.py`'s real `self_test()` — so the
actual SFT logic is tested exactly once, in exactly one place, same as it's
implemented.

## `catch_and_resume.sh` — keep a single-GPU run alive across crashes

`train_cpt.py` already self-resumes on its own — it checks for
`<save_dir>/training_state.pt` on startup, no `--resume` flag needed, just
re-run the same command and it picks up where it left off. What self-resume
alone doesn't give you is judgment about *whether* the checkpoint it's about
to resume from is actually good, and that's what this wraps around it: a
**loss-tagged checkpoint history** with rollback if the latest checkpoint's
loss spiked above the best one kept so far, a **bounded retry** for crashes
that keep happening at the same position (so a genuinely recurring bug
doesn't just retry silently forever, eating GPU-hours on a loop that was
never going to succeed), and a **stop-file** for requesting a clean shutdown
between attempts instead of having to reach for `kill -9`.

```
./catch_and_resume.sh
```

By default the supervisor runs `train_cpt.py` with `--cpt` (continued
pretraining). To supervise an SFT run instead, set `MODE=sft`:

```
MODE=sft ./catch_and_resume.sh
```

This switches the launched script to `train_sft.py` and drops the `--cpt`
flag (SFT uses its own builder). Everything else — save/resume, async
checkpointing, loss-rollback, bounded retry — works identically for both
modes.

## `preprocess_data.py` — dedup, filter, and pack training data

The rest of this pipeline assumes your JSONL is already reasonably clean, and
that assumption doesn't hold for most real data sources. This is the tool
that gets it there before it ever reaches `train_cpt.py`: exact dedup (drops
rows whose text field is identical to one already seen — no fuzzy/minhash
dedup, on purpose. Approximate dedup quality varies wildly by dataset, and a
false-positive drop silently throws away real training data with no way to
notice; if you need fuzzy dedup, run a dedicated tool like `datasketch`
upstream of this one), length filtering (`--min-chars`/`--max-chars` for a
fast tokenizer-free pass, or `--min-tokens`/`--max-tokens` if you'd rather
pay for exactness with a real `--tokenizer`), script filtering
(`--drop-scripts cjk,arabic,...`, reusing `prune_vocab.py`'s `classify()` —
the same character heuristic, not real language ID, so it catches distinctive
non-Latin script characters and nothing more subtle than that), and sequence
packing (combines short rows into sequences up to `--pack-seqlen` chars,
cutting the padding waste that `train_cpt.py`'s own `--pack` flag then
compresses further at collation time). `--dry-run` prints the stats — rows
in, dropped by reason, sequences packed — without writing anything, which is
worth doing once on new data before trusting the real run.

```
python3 preprocess_data.py --src data.jsonl --dst filtered.jsonl \
    --min-chars 50 --max-chars 10000 --drop-scripts cjk,arabic --pack-seqlen 2048
```

## `benchmark.py` — measure throughput and VRAM across configs

Guessing at batch size and sequence length on a new card wastes real
GPU-hours on trial and error. This tool replaces the guessing: it loads the
model, runs real forward + backward + optimizer-step iterations against
random input (dummy data, so no dataset needed — this measures the model
and the hardware, not what you feed it), and reports tokens/sec, peak VRAM,
and average step time. Pass several configs in one invocation
(`batch=2,seqlen=1024,dtype=bf16;batch=4,seqlen=512,dtype=fp8`) and it prints
a comparison table, so "does fp8 actually help on this card" or "is
batch=4/seqlen=512 faster than batch=2/seqlen=1024 for the same token count"
become a five-minute measurement instead of a guess baked into a multi-day
run.

```
python3 benchmark.py --model ./checkpoints/base_expanded_15b \
    --configs "batch=2,seqlen=1024,dtype=bf16;batch=4,seqlen=512,dtype=fp8"
```

### Generation benchmark (`--gen`)

For inference-focused metrics, `--gen` benchmarks generation throughput
instead of training. It measures **TTFT** (time-to-first-token, prefill
latency), **TPOT** (time-per-output-token, decode latency), total time, and
tokens/sec for a single prompt:

```
python3 benchmark.py --model ./checkpoints/base_expanded_15b --gen \
    --gen-prompt-len 2048 --gen-len 256
```

## `generate.py` — streaming inference from a trained checkpoint

Training produces a checkpoint; this is what actually talks to it. It loads
a checkpoint the same way `train_cpt.py` does, then generates with a real
`TextIteratorStreamer` so tokens print as they're produced instead of all at
once at the end of a potentially long generation — worth calling out because
`TextIteratorStreamer` doesn't stream on its own; it just pushes decoded text
onto a queue as `generate()` produces it, and something still has to run
`generate()` on a background thread while the main thread drains that queue,
or nothing prints until generation is already finished and the streamer's
already seen the whole response go by unread. This runs the same
AMD-specific flags as `train_cpt.py` (`--flash-attn`, `--dtype fp8`,
`--compile`, `--gfx-override`, `--hip-alloc-conf`), so the "runs on any
ROCm-capable AMD GPU" claim carries over to inference, not just training.
KV-cache is on by default here — the opposite of training's
`use_cache=False` — because generation without a cache is the one case where
that would actually cost you real wall-clock time, recomputing every prior
token's attention on every new token. Interactive mode (type prompts,
Ctrl+D to exit) or batch mode (`--input prompts.txt`, one prompt per line).

Inference optimization flags:

- **`--compile`** — `torch.compile()` the model. On MI300-class (gfx94x),
  auto-selects `mode="reduce-overhead"` (HIP graph capture of the decode step,
  1.5-3× TPOT improvement); on RDNA consumer cards, uses `mode="max-autotune"`.
  A 1-token warmup forward captures the decode shape for cudagraph.
- **`--static-cache`** — use HF `StaticCache` (pre-allocated KV tensors) instead
  of dynamic allocation. Pairs with `--compile --compile-mode reduce-overhead`
  for HIP graph capture. Only works for single-prompt generation (interactive
  mode); auto-disabled in `--input` batch mode (variable prompt lengths break
  the pre-allocated shape).
- **`--speculative`** — request speculative decoding via the model's MTP head.
  **Not yet implemented** (the MTP head isn't a standalone module; HF's
  `generate()` needs a separate `assistant_model`). The flag is accepted and
  prints an honest "not yet implemented" note. Standard decoding is used.
- **Batched generation** — when `--input` has multiple prompts, they're
  processed in a single batched forward pass (left-padded) instead of
  sequentially, giving 2-4× throughput for multi-prompt inference.

```
python3 generate.py --model ./checkpoints/model_cpt_1 --flash-attn --dtype fp8
python3 generate.py --model ./checkpoints/model_cpt_1 --compile --static-cache
python3 generate.py --model ./checkpoints/model_cpt_1 --input prompts.txt
```

## `compress_model.py` — quantize any model (int8/int4/fp8)

Takes any HuggingFace-format checkpoint and produces a quantized version using
torchao. Supports int8 (~2x smaller, negligible loss), int4 (~4x smaller,
minimal loss), and fp8 (~2x smaller, best on AMD CDNA3+: MI300X/MI300A/MI325X/MI350).
All three work on ANY AMD card — the weights are dequantized to bf16 for the
matmul, so no special hardware is required (fp8 gets native-speed matmuls on
the MI300 family, but still works on everything else). Auto-detects nested
(Gemma-4) vs flat (Llama/Mistral/Qwen) config layouts.

```
python3 compress_model.py --src ./checkpoints/base_15b --dst ./checkpoints/base_15b_int4
```

## `evaluate.py` — batch perplexity evaluation

Computes mean cross-entropy loss and perplexity on a JSONL dataset (each line
needs a `"text"` field) using a trained checkpoint. Malformed lines are
skipped with a warning instead of crashing. Uses `torch.inference_mode()` and
passes `attention_mask` so padded positions don't skew the loss. Supports all
dtypes (fp32/fp16/bf16/fp8) via the shared `runtime.DTYPE_MAP` +
`resolve_dtype`, with fp8 falling back to bf16 on hardware without native
fp8. Honors `--gfx-override`/`--hip-alloc-conf` for consumer AMD cards, same
as `generate.py`.

```
python3 evaluate.py --model ./checkpoints/model_cpt_1 --data eval.jsonl --batch-size 4
```

## `export_gguf.py` — export to GGUF for llama.cpp

Thin wrapper around llama.cpp's `convert_hf_to_gguf.py`. Auto-detects the
convert script in common locations; if not found, prints the exact command to
run manually. Supports all GGUF quant types (`--outtype f16`, `q4_k_m`,
`q8_0`, ...).

```
python3 export_gguf.py --src ./checkpoints/model --dst model.gguf --outtype q4_k_m
```

## `export_onnx.py` — export to ONNX

Exports the base model (not MTP modules) to ONNX for inference runtimes that
consume it. Supports fp32/fp16/bf16/fp8 (fp8 loads bf16, matching the rest of
the toolkit). Dynamic batch + sequence axes so the exported graph isn't
locked to one input shape.

```
python3 export_onnx.py --src ./checkpoints/model --dst model.onnx --dtype bf16
```

## `export_safetensors.py` — consolidate sharded checkpoints

Merges a sharded checkpoint (`model.safetensors.index.json` + multiple shards)
into a single `model.safetensors` file. Copies all non-weight files
(config.json, tokenizer, chat_template, etc.) from the source so the output
directory is loadable via `from_pretrained` on its own. Optional
`--max-shard-bytes` re-shards to a target size.

```
python3 export_safetensors.py --src ./checkpoints/model_sharded --dst ./checkpoints/model_consolidated
```

### `train_cpt.py` flag reference

| Flag | Default | Fallback | Notes |
|---|---|---|---|
| `--flash-attn` | off | standard attention | Requires `flash-attn` built for ROCm |
| `--dtype fp8` | bf16 | bf16 (with warning) | Runtime gfx94x gate; needs `torchao` |
| `--compile` | off | eager mode | `--compile-mode` selects mode |
| `--compile-mode` | max-autotune | — | `default`/`reduce-overhead`/`max-autotune` |
| `--ddp` | off | — | Launch via `torchrun --nproc_per_node=N` |
| `--fsdp` | off | — | Shards params across ranks; `--ddp` mutually exclusive |
| `--sharding-strategy` | full | — | `full`/`shard-grad-op`/`no-shard` (FSDP only) |
| `--accum N` | 1 | — | Effective batch = `batch * accum * world_size` |
| `--hip-alloc-conf` | expandable_segments:True | — | `PYTORCH_HIP_ALLOC_CONF` value |
| `--gfx-override` | auto-detect | — | Force `HSA_OVERRIDE_GFX_VERSION` |
| `--profile <dir>` | off | — | `torch.profiler` trace (Perfetto) |

## `tensor_parallel.py` — auto-detect multi-GPU, run with pipeline parallelism

Detects how many AMD GPUs are available and distributes the model across them
using an explicit, layer-balanced device map (pipeline parallelism — different
layers on different GPUs, with activations passed between them). On a node of
identical GPUs (e.g. 8x MI300X), this balanced split is better than HF's
`device_map="auto"` greedy memory fit, which can leave one GPU underloaded and
another holding the LM head + embeddings + last layers (a large pipeline
bubble). Use `--device-map auto` to fall back to HF's automatic assignment, or
`--device-map single` to force single-GPU. If only 1 GPU is detected, falls
back to single-GPU generation automatically. Supports interactive prompts or
batch mode (`--input prompts.txt`), flash attention (`--flash-attn`), and
streaming token-by-token output. Uses `rocm_env.setup_rocm_env()` for the gfx
override, so the "every AMD device" gfx-override auto-detection carries over.

```
python3 tensor_parallel.py --model ./checkpoints/base_15b
```

## `smart_hipify.py` — intelligent CUDA→HIP converter

Smarter than AMD's stock `hipify-perl`. Does the same API name substitutions
(`cudaMalloc`→`hipMalloc`, etc.) but ALSO: detects CUDA library calls
(cuBLAS/cuDNN/cuSPARSE) that have NO drop-in HIP equivalent and flags them with
`/* HIPIFY: TODO */` comments instead of silently producing broken code; auto-adds
`#include <hip/hip_runtime.h>`; warns about CUDA headers with no HIP mapping;
counts `__global__` kernels; and produces a full diff-style report of every
change. The "smart" part is being honest about what can and can't be automated.

```
python3 smart_hipify.py --src kernel.cu --dst kernel.cpp
python3 smart_hipify.py --src ./cuda_project/ --dst ./hip_project/ --recursive
```

## Standalone utilities

Four of these back `train_cpt.py` directly and are independently useful on
their own merits: optimizer construction, async checkpoint writes, the
optimizer-type resume guard, and local-cache data streaming. A fifth,
`oom_guard.sh`, is a memory-safety guard whose poll/warn/kill pattern is generic (the implementation uses Linux `/proc/meminfo` and ROCm's `rocm-smi`).

**`bnb_optimizer.py`** exists because "which optimizer did this run
actually get" turns out to matter a lot on a single GPU, and it's not a
question you want answered differently by two copies of the same
try/except scattered across two scripts. It tries bitsandbytes' 8-bit Adam
first — each moment buffer (first and second) at roughly 1 byte/param vs
fp32 AdamW's 4 bytes/param/moment (a ~4x reduction in total optimizer state:
2 moments × 1 byte = 2 bytes/param for 8-bit vs 2 × 4 = 8 bytes/param for
fp32), which is the difference between
comfortably fitting a large model plus its optimizer state on an 80GB+ card
and being one missing pip install away from an OOM. If bitsandbytes isn't
importable, it falls back to plain `torch.optim.AdamW` with an explicit
warning. The fallback's failure mode isn't a crash at step 0 — it's an OOM
dozens of iterations in, once the
roughly 4x-larger optimizer state has actually finished allocating across
all the trainable params. That delay is exactly what makes it confusing to
debug if you don't already know to check for a silently-missing
bitsandbytes install first. `build_optimizer(model, lr, weight_decay)`
returns both the optimizer and which kind it built, so a caller can log the
decision instead of discovering it three OOMs later.

```python
from bnb_optimizer import build_optimizer
optimizer, kind = build_optimizer(trainable_params, lr=8e-7, weight_decay=0.01)
```

**`async_checkpoint.py`** is the background-thread checkpoint writer used by
`train_cpt.py`. Serializing tens of GB to a possibly-slow disk or NFS mount
is slow, and there's no reason the GPU should sit idle waiting for it. The
class splits the work into two phases — a synchronous GPU-to-CPU snapshot
(brief, and it has to be synchronous, because the GPU tensors are about to
be mutated by the very next training step), followed by an asynchronous
disk write that only ever touches the CPU copy and is safe to run
concurrently with several more training steps. It's bounded to one in-flight
write at a time — `save()` will block on any still-running previous write
before starting a new snapshot — which trades an occasional wait for a hard
guarantee against unbounded CPU-RAM growth if writes ever fall behind the
checkpoint interval. It writes to local disk only, atomically (temp
directory, then rename), and getting checkpoints onto durable or shared
storage from there — a periodic rsync, say — is left as a deliberately
separate concern.

```python
from async_checkpoint import AsyncCheckpointer
ckpt = AsyncCheckpointer()
ckpt.save(model, optimizer, step, save_dir, tokenizer=tokenizer)
ckpt.wait_for_pending()   # call before process exit
```

**`local_cache_stream.py`** generalizes a pattern built to survive an
unreliable network on a training box that's otherwise perfectly capable of
running for days unattended. The idea has two halves. The write side reads
from *any* Python generator — not just a specific HF dataset pipeline — and
durably materializes it to a local JSONL file, incrementally, with periodic
flushing, and it stops early and cleanly if the source generator raises
partway through, rather than losing the entire capture to one exception at
row 300,000 of a 500,000-row target. The read side loads that finished
cache into memory once, shuffles it with a given seed, and yields rows in a
loop, reshuffling on every full pass so a long run doesn't see the exact
same row order repeat forever. `train_cpt.py`'s `--cpt-cache` flag imports
`stream_from_cache` from here directly.

```python
from local_cache_stream import materialize_to_cache, stream_from_cache
materialize_to_cache(my_generator, "./cache/data.jsonl", target_rows=500_000)
for row in stream_from_cache("./cache/data.jsonl", seed=42):
    ...
```

**`optimizer_compat_guard.py`** is small — one function, really — but it
guards against a failure mode that's genuinely nasty because of *when* it
shows up. Loading a checkpoint's optimizer state into a different optimizer
class than the one that saved it isn't "ignored, harmless." It's been
observed to silently accept the mismatched state and inflate GPU memory
well past what the current optimizer actually needs, and then OOM on the
very first forward pass of the resumed run — which means the failure
doesn't happen at load time, when you'd notice it immediately, but a step
later, minutes into a run you thought had already resumed cleanly. The
realistic way this happens here: you resume without bitsandbytes installed
after training with it, or the reverse (see `bnb_optimizer.py` above).
`check_optimizer_compat()` compares the saved and current optimizer class
names and, on any mismatch, says so and recommends skipping the
optimizer-state load entirely — restart momentum fresh, keep the step
count. Losing Adam's momentum on a switch is a known, bounded cost. Silent
memory corruption is not, and that's the whole reason this exists as its
own guarded decision instead of an assumption baked into the resume path.

```python
from optimizer_compat_guard import check_optimizer_compat
ok, message = check_optimizer_compat(saved_optimizer_type, current_optimizer_type)
```

**`oom_guard.sh`** started as a Mac/Metal script written the day a kernel
panic actually happened: concurrent GPU-memory pressure from two processes
sharing one card corrupted the driver's memory refcounting badly enough to
take the whole kernel down. The fix wasn't clever — poll free memory every
30 seconds, log a warning once it gets tight, and if it crosses a harder
emergency threshold, send SIGTERM to the training process so it dies
*before* the OS or driver reaches an unrecoverable state, not after. That
pattern doesn't care what OS or GPU vendor is underneath it, so this port
swaps the Mac-only `top -l 1` memory parsing for a read of Linux's
`/proc/meminfo` (`MemAvailable`, which already accounts for reclaimable
cache — a better number than raw free memory for deciding whether the
kernel is actually under pressure), which is the realistic target for an
AMD ROCm training server. It now also polls **GPU VRAM** via
`rocm-smi --showmeminfo vram` (the failure mode that actually matters for
GPU training — system-RAM polling alone can't see a VRAM OOM coming). It
parses rocm-smi's JSON output first (structured, robust) with a text-output
fallback, applies the same warn/emergency-threshold pattern as the
system-RAM check, and degrades gracefully: if `rocm-smi` isn't on PATH or
parsing fails, it logs once and skips VRAM checks (keeps the system-RAM
check working on non-ROCm boxes) rather than crashing the guard. One
design note carried over unchanged from the original: if the process being
watched has no SIGTERM handler, this is a hard, immediate kill, not a
clean save, and that's intentional — the goal is to stop before memory
pressure causes real damage, not to guarantee graceful shutdown after the
fact. Pair it with `train_cpt.py`, though, and you get the graceful case
for free: `train_cpt.py` installs its own SIGTERM handler that checkpoints
before exiting, so the two together behave as a real clean-save-then-exit
rather than a hard kill.

```
nohup bash oom_guard.sh <training_pid> [warn_free_mb] [emergency_free_mb] [poll_sec] [vram_warn_mb] [vram_emergency_mb] > oom_guard.log 2>&1 &
```

## `rocm_env.py` — AMD GPU arch detection + override

The single biggest blocker to running on "every AMD device": ROCm PyTorch
wheels are compiled for a handful of gfx architectures, and a card whose
arch isn't in that list (common on consumer RDNA1/2 cards, older
Fiji/Polaris) will import torch fine but fail at the first kernel launch
with "no kernel image is available for execution on the device." The fix is
to set `HSA_OVERRIDE_GFX_VERSION` to a compatible arch **before** the
PyTorch runtime initializes.

`rocm_env.py` does this automatically. `train_cpt.py` calls
`setup_rocm_env()` at startup (before `import torch`); it probes the GPU's
gfx arch via `rocm-smi` or `/sys/class/kfd`, compares against torch's
compiled-in arch list, and overrides only if the detected arch isn't
already supported — picking the closest same-family (`gfxNN`) arch that IS
in the list. If no family match exists, it warns loudly and doesn't
override (a wrong cross-family override can cause silent numerical errors).
You can force a specific value with `--gfx-override gfx1100`.

```python
from rocm_env import setup_rocm_env
setup_rocm_env()          # auto-detect + override if needed
import torch              # safe to import now
```

Standalone (CLI + self-test, no GPU required):
```
python3 rocm_env.py --selftest
python3 rocm_env.py --gfx-override gfx1100
```

## `pretokenize.py` — offline tokenization cache

Pre-tokenizes JSONL data into sharded `.pt` files of ready-to-stack
`input_ids`/`labels` tensors, so the training loop can skip per-step
tokenization entirely (the biggest single-GPU throughput win for SFT —
`build_sft_example` is O(n_turns²) in `apply_chat_template` calls). Supports
SFT (chat-template masking) and CPT (raw-text, no masking) modes.

```
python3 pretokenize.py --src ./data/train.jsonl --tokenizer ./checkpoints/base \
    --dst ./cpt_cache/tokenized --mode sft --shard-size 10000 --max-seq-len 2048
```

## `serve.py` — OpenAI-compatible inference server

An OpenAI-compatible FastAPI server exposing `/v1/chat/completions` with SSE
streaming. Loads a checkpoint with the same optimization flags as
`generate.py` (`--flash-attn`, `--dtype`, `--compile`). Supports
`--static-cache` and `--speculative` (MTP head draft model). Requires
`fastapi`, `uvicorn`, and `pydantic` (installed in the Docker image; listed
as optional in `requirements.txt`).

```
python3 serve.py --model ./checkpoints/model_cpt_1 --port 8000 --flash-attn
# Then: curl http://localhost:8000/v1/chat/completions ...
```

## `rocprof_trace.py` — AMD rocprof profiling wrapper

Wraps AMD's `rocprof --stats --hip-trace` and parses the resulting
`*.stats.csv` to report per-HIP-kernel durations, GPU utilization, and HBM
bandwidth estimates. This is the tool an AMD engineer asks for first when a
training run is slower than expected — it gives the kernel-level breakdown
that `torch.profiler` cannot.

```
python3 rocprof_trace.py -- python3 train_cpt.py --model ... --iters 10
python3 rocprof_trace.py --report ./rocprof_output
```

## `vram_log.py` — VRAM time-series logger

A background process that polls `rocm-smi` + `torch.cuda.memory_allocated`
at a fixed interval and writes a CSV time-series of per-GPU VRAM usage.
Read-only sibling of `oom_guard.sh` — useful for post-hoc analysis of
when/why VRAM spiked during a training run.

```
nohup python3 vram_log.py --output vram.csv --interval 5 > vram_log.out 2>&1 &
```

## Export tools

Three thin wrappers for exporting a trained checkpoint to other formats:

- **`export_safetensors.py`** — consolidates a sharded checkpoint into a single
  `model.safetensors` file (useful for inference servers that expect one file).
- **`export_onnx.py`** — exports to ONNX format for cross-framework deployment.
- **`export_gguf.py`** — exports to GGUF format for `llama.cpp` / Ollama.

```
python3 export_safetensors.py --src ./checkpoints/model_cpt_1 --dst ./model.safetensors
python3 export_onnx.py --src ./checkpoints/model_cpt_1 --dst ./model.onnx
python3 export_gguf.py --src ./checkpoints/model_cpt_1 --dst ./model.gguf
```

## Tips

- **Reinstall `bitsandbytes` explicitly on every fresh container.** It's easy
  to lose silently on a rebuild, and the failure mode isn't a crash at step 0
  — it's an OOM dozens of iterations in, once the ~4x-larger fallback AdamW
  optimizer state has fully allocated. Check `train_cpt.py`'s `optimizer:`
  log line if a run OOMs later than expected.
- **Checkpointing is local-disk only, no cloud object store.** For
  cross-instance durability, sync the checkpoint directory out on your own
  schedule (a periodic rsync, say) — there's no in-process cloud upload.
- **`train_cpt.py`'s optional local-JSONL cache mode** (`--cpt-cache`) trains
  with zero network dependency once the cache is built, cycling it
  indefinitely — useful when live streaming depends on a network path you
  don't fully trust for a multi-day run.
- **Resuming across a different optimizer type is guarded, not silently
  accepted.** Loading fp32 AdamW state into a bitsandbytes Adam8bit instance
  (or the reverse) inflates memory past what the current optimizer needs and
  OOMs on the first forward pass. `train_cpt.py` checks the saved optimizer's
  class before loading (via `optimizer_compat_guard.py`) and skips the
  optimizer state — restarting momentum, keeping the step count — on a
  mismatch.
- **Test both directions of the batch-size-vs-seqlen tradeoff.** Attention's
  `O(seqlen²)` scaling means the same total tokens/step can use very
  different amounts of memory depending on how you split batch vs. sequence
  length — a smaller batch at a longer sequence length isn't automatically
  cheaper, or automatically more expensive, than the reverse. `benchmark.py`
  turns that comparison into a five-minute measurement instead of a guess
  baked into a multi-day run.
- **`TextIteratorStreamer` needs a background thread, or it prints nothing
  until generation finishes.** It only pushes decoded text onto a queue as
  `generate()` produces it; something has to drain that queue on a separate
  thread while `generate()` runs, or the "streaming" output arrives all at
  once at the end. `generate.py` runs `generate()` on a `threading.Thread`
  and iterates the streamer on the main thread.
- **`torchao`'s fp8 weight-only quantization API differs by version:** older
  releases expose a `float8_weight_only()` function; newer ones replaced it
  with a `Float8WeightOnlyConfig` class passed to `quantize_()`.
  `requirements.txt` pins `torchao>=0.5.0` with no upper bound, so either
  could be installed — `generate.py` tries the function
  first and falls back to the config class, so `--dtype fp8` works across
  that version range rather than only whichever API happened to be current
  when the code was written.

## Troubleshooting

- **"no kernel image is available for execution on the device"** — your AMD
  GPU's gfx arch isn't in the torch wheel's compiled list. `train_cpt.py`
  calls `rocm_env.py` automatically; check its log line for what it detected
  and whether it set an override. If auto-detection didn't find a match,
  force one with `--gfx-override gfx1100` (substitute your closest family
  arch). See [`rocm_env.py`](#rocm_envpy--amd-gpu-arch-detection--override).
- **OOM dozens of steps in (not at step 0)** — almost always a silently
  missing `bitsandbytes`. The fallback to plain AdamW uses ~4x more optimizer
  memory; it allocates lazily across params, so the OOM hits later, not at
  load. Check `train_cpt.py`'s `optimizer:` log line — if it says `AdamW`
  instead of `Adam8bit`, install bitsandbytes. The Dockerfile bakes it in.
- **Optimizer mismatch on resume** — `train_cpt.py` logs whether it loaded or
  skipped the optimizer state. "skipped" means the saved and current optimizer
  classes differ (e.g. trained with bitsandbytes, resuming without it).
  Momentum restarts fresh; the step count is preserved. This is intentional
  (see `optimizer_compat_guard.py`), not a bug.
- **Vocab size silently reverts to 262144 on load** — some Gemma-4 configs
  store `vocab_size` in two places; `prune_vocab.py` fixes both by default
  (the default `--vocab-size-paths` covers both Gemma-4 locations). Only pass
  `--vocab-size-paths` if your config nests `vocab_size` somewhere non-standard.
- **Configuring `catch_and_resume.sh` for your own run** — copy
  `config.env.example` to `config.env` and edit the values there; the script
  sources it automatically rather than requiring edits to the script itself.
- **Async checkpoint write failed** — `AsyncCheckpointer` captures
  background-thread exceptions and re-raises them on the next `save()` /
  `wait_for_pending()` call, so a failed write (disk full, NFS error) stops
  training with a real error instead of continuing checkpoint-less. The
  prior checkpoint is retained as `.prev` for recovery.
- **Multi-GPU hang / "NCCL communicator init" error** — ROCm's NCCL (RCCL)
  sometimes needs environment variables for multi-GPU to work on certain node
  topologies. If `--ddp` or `--fsdp` hangs at the first all-reduce:
  - `NCCL_SOCKET_IFNAME=hsn0` (or `eth0`, `ibs5` — the high-speed interface on
    your node; use `ip addr` to find it). Without this NCCL may pick a slow
    management interface and hang.
  - `NCCL_P2P_DISABLE=1` — disables peer-to-peer (XGMI) if it's flaky on
    your topology. Slower but unblocks.
  - `NCCL_IB_DISABLE=1` — disables InfiniBand if present and problematic.
  - `NCCL_DEBUG=INFO` — logs NCCL's topology discovery, useful for diagnosing.
  Set these in the environment before `torchrun`:
  `NCCL_SOCKET_IFNAME=hsn0 torchrun --nproc_per_node=8 train_cpt.py --fsdp ...`

## Testing

Every tool ships a `--selftest` (CPU-only, no GPU needed). The pytest
suite in [`tests/`](tests/) covers the transformation tools
(`prune_vocab.py`, `prune_embeddings_torch.py`, `expand_model.py`) against
tiny synthetic checkpoints, and the two shell scripts
(`catch_and_resume.sh`, `oom_guard.sh`) against real substrate, not mocks:
[`tests/test_shell.py`](tests/test_shell.py) drives the supervisor with the
REAL `train_cpt.py` at tiny scale — a real 2-layer GPT-2 checkpoint, real
JSONL data, real optimizer steps and checkpoint writes, real SIGKILLs
mid-run, real resume, a real data-regression rollback, real history
pruning. The OOM guard runs against real captured `/proc/meminfo` files
(one captured under genuine allocation pressure) and real captured
`rocm-smi` output from an Instinct MI300, replayed through the guard's
documented `OOM_GUARD_MEMINFO` / `OOM_GUARD_ROCM_SMI` hooks into the same
`vram_parse.py` code it calls on real hardware — see
[`tests/fixtures/README.md`](tests/fixtures/README.md) for each fixture's
provenance. Removing the old stubbed tests is what surfaced two real
bugs: the VRAM parser waited for a `VRAM Free Memory (B)` field rocm-smi
has never emitted (VRAM monitoring was a silent no-op on real hardware),
and the trainer's "full-model" default froze the embeddings and LM head.
CI (`.github/workflows/selftest.yml`) runs every selftest plus the full
pytest suite on every push/PR.

```bash
# Run all self-tests + pytest locally (CPU-only):
for f in train_cpt.py async_checkpoint.py bnb_optimizer.py \
         local_cache_stream.py optimizer_compat_guard.py \
         rocm_env.py mtp_head.py train_sft.py \
         preprocess_data.py benchmark.py generate.py \
         compress_model.py tensor_parallel.py smart_hipify.py \
         evaluate.py export_gguf.py export_onnx.py export_safetensors.py \
         pretokenize.py serve.py rocprof_trace.py vram_log.py \
         modeling_custom.py prune_vocab.py prune_embeddings_torch.py; do
  python3 "$f" --selftest
done
pytest tests/ -v
```

`train_sft.py --selftest` checks its own argv-rewrite logic and then
delegates straight to `train_cpt.py`'s real `self_test()` — no separate
SFT-logic test exists because there's no separate SFT-logic implementation
to test.

`.gitignore` keeps the usual local-only noise (`.venv/`, `__pycache__/`,
`.pytest_cache/`, `.DS_Store`) and `config.env` specifically — the file
`catch_and_resume.sh` reads its real paths from, generated from
`config.env.example`, never meant to be committed since it'll have your
actual filesystem layout in it.

## Requirements

See [`requirements.txt`](requirements.txt) for pinned versions, or use the
[`Dockerfile`](Dockerfile), which starts from a pinned ROCm/PyTorch base image
and installs the toolkit + its deps via `pip install -e .[train,infer,dev]`
(the image includes the toolkit itself at `/work`):

- `torch` (ROCm build for AMD GPUs — install from AMD's index, not PyPI; it's
  deliberately not in `requirements.txt`)
- `safetensors`
- `numpy`
- `transformers==5.7.0` — a hard pin, not a suggestion: Gemma-4 support
  (`Gemma4Config` / `model_type="gemma4"`) doesn't exist at all in the `4.x`
  line and doesn't land until partway through the `5.x` line; `5.7.0` is the
  version confirmed to register it correctly. If you're on a different `5.x`
  version, check whether your `Gemma4Config` registers `model_type` as
  `"gemma4"` or `"gemma4_unified"` — `prune_vocab.py` handles that specific
  mismatch.
- `bitsandbytes` (8-bit Adam; falls back to plain AdamW at ~4x optimizer
  memory if unavailable)
- `tensorboard` (optional; for `--tb` logging — not bundled with torch, install
  separately; if absent, `--tb` warns and falls back to stdout)
- `flash-attn` (optional; for `--flash-attn` — build from source on ROCm with
  `pip install flash-attn --no-build-isolation`; falls back to standard attention)
- `torchao` (optional; for `--dtype fp8` — fp8 training on MI300X/MI325X; falls
  back to bf16 if absent)

`requirements.txt` lists tested-known-good versions for convenience, not as a
strict constraint — if your ROCm stack needs a different torch, override it.
The only hard pin is `transformers` (the Gemma4Config model_type registration
differs across versions).

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the ground rules. Short version:
no claims the code doesn't back up, no mocked self-tests, and model-family
constants go in CLI flags, not new hardcoded branches. If you add a tool,
give it a `--selftest` (or, if it's a transformation tool that needs a real
checkpoint to run, pytest coverage of its logic instead — see `tests/`
above for what that looks like in practice).

## Design rationale

This toolkit started from a single-GPU constraint but was designed to scale
without changing tools. The same `train_cpt.py` handles one card (windowed
layer-freezing + gradient checkpointing) or a cluster (`--ddp`/`--fsdp` via
`torchrun`). Scaling is a flag, not a rewrite.

**Full-parameter training only** — no LoRA, no adapters. A low-rank
approximation isn't training the model; it's training a cheaper stand-in.
That tradeoff doesn't improve with more GPUs.

**Failure survival is a first-class concern.** Checkpoint atomicity (two-phase
`os.replace`), auto-resume with no flags, and `catch_and_resume.sh`'s
supervisor loop exist because rented hardware fails. The `--ddp`/`--fsdp`
SIGTERM broadcast ensures all ranks checkpoint together on preemption.

**ROCm-specific, not CUDA-assumed.** The `rocm_env.py` gfx arch detector was
written after hitting a real, silent KFD `gfx_target_version` misdetection on
MI300X. The FP8 capability gate (`get_device_capability` check) prevents
`_scaled_mm` crashes on non-gfx94x cards. The flash-attn gate excludes
gfx8xx/gfx900 where ROCm wheels don't ship kernels.

**Verified, not assumed.** Every fix described in this README — the checkpoint
corruption window, the GQA-expansion crash, the DDP eval deadlock, the FSDP
tied-weight duplication — was found by reading the code path and reproducing
the failure, not by trusting comments. See [Testing](#testing) for what
actually runs before anything here is considered done.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
