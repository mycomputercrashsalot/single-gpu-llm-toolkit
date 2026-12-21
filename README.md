# single-gpu-llm-toolkit

twenty-three standalone tools (twenty-one Python, two shell) for adapting an
LLM checkpoint on a single GPU: AMD ROCm, NVIDIA CUDA, or Apple MLX — one
toolkit, three vendors. no cluster and no orchestration framework.
multi-gpu nodes work too, through `--ddp`/`--fsdp` (torch.distributed), but
the target is one card.

the pipeline runs from base checkpoint to trained model: shrink the
tokenizer, grow the model's width and depth, continue-pretrain or
fine-tune it, and survive the ways a single GPU fails mid-run. the
supporting tools cover the rest of the path: `preprocess_data.py` cleans
the data, `benchmark.py` compares configs before you commit to a long
run, `generate.py` and `serve.py` talk to the trained model,
`evaluate.py` measures perplexity, and the three `export_*.py` tools
convert a checkpoint to GGUF/ONNX/safetensors.

every tool runs on its own; use the whole pipeline or just the piece that
solves your problem. the canonical order, if you use them together:

```
[preprocess_data.py] → prune_vocab.py → prune_embeddings_torch.py → expand_model.py → [mtp_head.py] → train_cpt.py / train_sft.py → [generate.py]
```

everything in brackets, and every step before training, is optional.
training against an unmodified base checkpoint with raw JSONL is a normal
way to use `train_cpt.py` alone. `benchmark.py` sits outside the chain:
run it against any checkpoint, at any point, to measure a config.

training is full-parameter only. no LoRA, no adapters. on a card that
cannot hold gradients and optimizer state for the whole model, `--start`
and `--end` freeze everything outside a layer window, so a smaller card
trains a real slice of the weights instead of a low-rank approximation.
gradient checkpointing is on by default, and `bnb_optimizer.py` uses
8-bit Adam with an AdamW fallback. the same flags scale down to a 24GB
card and up to an 80GB one.

nothing is pinned to the hardware it was built on. the training loop
never branches on device name or VRAM; batch size, sequence length, and
the layer window are plain CLI flags. `backends/rocm.py` and
`config/presets.py` do read the gfx arch and VRAM tier, but only to pick
defaults, never to block a run. this was built and run on an MI300X, and
nothing in it requires one.

when a run dies, `train_cpt.py` checkpoints every `--checkpoint-every`
steps (500 by default), and the write is atomic: the new checkpoint is
built in a temp directory and promoted with two `os.replace()` calls, so
a `kill -9` or host reset mid-write cannot corrupt the previous one. on
restart it picks up from `<save_dir>/training_state.pt` automatically; a
crash costs at most one checkpoint interval of work.

`catch_and_resume.sh` is the supervisor on top: it relaunches training
after any exit, up to a same-position retry cap so a broken config cannot
retry forever, and it rolls back to the best loss-tagged checkpoint on a
regression. `oom_guard.sh` is narrower. it watches system RAM and VRAM
and sends a clean SIGTERM before a hard OOM can take the driver down. it
does not relaunch anything itself. run the two together and an unattended
run kills cleanly and comes back on its own.

model-specific constants are CLI flags defaulting to the Gemma-4 layout
these tools were built against: embedding tensor key names, vocab_size
config paths, layer prefixes, sharding size, depth/width step sizes, GQA
head count. submodule key suffixes come from a model-family registry
(`models/registry.py`), auto-detected from `config.json`'s `model_type`
before any tensor is touched and overridable with `--model-family`.
GPT-2 is supported end to end: its fused `c_attn` is a Conv1D with the
weight stored transposed, so width expansion pads the opposite axis,
biases grow in lockstep, and the GQA pass is skipped. that path is
verified against a real GPT-2 checkpoint (expand, clean
`from_pretrained` load, clean forward pass). Phi-3, Falcon, MPT, and
BLOOM also use fused-qkv naming but still need per-architecture code;
for now they fail with a clean `KeyError` on a missing tensor key rather
than doing the wrong thing silently.

testing: every Python tool ships a `--selftest`. the transformation tools
that need real checkpoints are covered by pytest logic tests instead, and
the two shell scripts are covered by `tests/test_shell.py` with faked
`/proc/meminfo`, stubbed `rocm-smi`, and a fake `train_cpt.py`. see
[testing](#testing).

## table of contents

- [installation](#installation)
- [quickstart](#quickstart)
- [package layout](#package-layout)
- [tools](#prune_vocabpy--shrink-a-tokenizer-you-dont-need-in-full)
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
  - [`lr_find.py`](#lr_findpy--learning-rate-range-test)
  - [`compress_model.py`](#compress_modelpy--quantize-any-model-int8int4fp8)
  - [`tensor_parallel.py`](#tensor_parallelpy--auto-detect-multi-gpu-run-with-pipeline-parallelism)
  - [`smart_hipify.py`](#smart_hipifypy--intelligent-cudahip-converter)
  - [standalone utilities](#standalone-utilities)
  - [`rocm_env.py`](#rocm_envpy--amd-gpu-arch-detection--override)
  - [`pretokenize.py`](#pretokenizepy--offline-tokenization-cache)
  - [`serve.py`](#servepy--OpenAI-compatible-inference-server)
  - [`evaluate.py`](#evaluatepy--batch-perplexity-evaluation)
  - [`rocprof_trace.py`](#rocprof_tracepy--amd-rocprof-profiling-wrapper)
  - [`vram_log.py`](#vram_logpy--vram-time-series-logger)
  - [export tools](#export-tools)
- [tips](#tips)
- [troubleshooting](#troubleshooting)
- [testing](#testing)
- [requirements](#requirements)
- [contributing](#contributing)
- [design rationale](#design-rationale)
- [license](#license)

## installation

**option 1: Docker (recommended — bakes in all deps including ROCm torch):**

```bash
docker build -t single-gpu-llm-toolkit .
docker run --device /dev/kfd --device /dev/dri --group-add video \
           --shm-size 64G -v $(pwd):/work -w /work -it single-gpu-llm-toolkit \
           python3 train_cpt.py --model ... --save ...
```

**option 2: pip (install your vendor's torch first — the ROCm build from
[AMD's index](https://pytorch.org/get-started/locally/), CUDA from pypi or
the standard wheel — then the rest):**

```bash
pip install -r requirements.txt
```

`requirements.txt` lists tested-known-good versions. `torch` is not in it —
on ROCm the build must come from AMD's index, not pypi; on CUDA/MLX install
torch (or nothing but `mlx` + `mlx-lm`) before this step.

**AMD consumer/older cards:** if your GPU's gfx arch isn't in the torch
wheel's compiled list (common on rdna1/2, older cards), `train_cpt.py` calls
`rocm_env.py` automatically at startup to detect and set
`HSA_OVERRIDE_GFX_VERSION`. see [`rocm_env.py`](#rocm_envpy--amd-gpu-arch-detection--override)
below. you can also force it with `--gfx-override gfx1100`.

**Apple silicon:** the eval and LR tools run natively on MLX — `pip install
mlx mlx-lm` and the auto-detected backend picks it up. MLX consumes
mlx-format checkpoints (`mlx_lm convert` converts a torch checkpoint);
training on MLX is the one path this toolkit does not ship — training is
torch on ROCm/CUDA/CPU.

### supported AMD hardware

this toolkit targets the full AMD ROCm lineup, not just mi300x. the
legacy instinct cards (mi50/mi60 = gfx906, MI100 = gfx908) are detected
and warned about loudly at startup — ROCm 7.x no longer ships prebuilt
compute libraries for them, so the failure would otherwise surface hours
into a run as an inscrutable `TensileLibrary file not found`. what still
works on those cards, what doesn't, and how to build the libraries from
source is in [`legacy-gpu-support.md`](legacy-gpu-support.md).

gfx-override auto-detection (`rocm_env.py`) handles the arch-mismatch case
that hits consumer cards most; the arch gates in `backends/rocm.py` advertise
FP8 / flash-attn only where ROCm actually has kernels. a `--preset` selects
sane batch / sequence-length / accumulation defaults for each class.

| gfx arch | product | VRAM | BF16 | flash-attn | FP8 | preset |
|----------|---------|------|------|------------|-----|--------|
| gfx900 | MI25 (Vega 20) | 16GB | ✗ | ✗ | ✗ | `MI25-16g` |
| gfx908 | MI100 | 32GB | ✓ | ✓ | ✗ | — |
| gfx90a | MI250 / MI250X (per GCD) | 64GB | ✓ | ✓ | ✗ | `MI250-64g` |
| gfx940 | MI300A (APU) | ~96GB | ✓ | ✓ | ✓ | `mi300x-80g` |
| gfx941 | MI325X | 192GB | ✓ | ✓ | ✓ | `mi300x-192g` |
| gfx942 | MI300X | 192GB | ✓ | ✓ | ✓ | `mi300x-192g` |
| gfx950 | MI350 | 288GB | ✓ | ✓ | ✓ | `mi300x-192g` |
| gfx1030/1031 | RX 6800 / 6900 (RDNA2) | 16GB | ✓ | ✓ | ✗ | `rx6800-16g` |
| gfx1032 | RX 6700 XT (RDNA2) | 12GB | ✓ | ✓ | ✗ | `rx6700xt-12g` |
| gfx1032 | RX 6600 (RDNA2) | 8GB | ✓ | ✓ | ✗ | `rx6600-8g` |
| gfx1100/1101/1102 | RX 7900 XTX / xt (RDNA3) | 24/20GB | ✓ | ✓ | ✗ | `rx7900xtx-24g` / `rx7900xt-20g` |
| gfx1102 | RX 7700 XT (RDNA3) | 12GB | ✓ | ✓ | ✗ | `rx7700xt-12g` |
| gfx1102 | RX 7600 (RDNA3) | 8GB | ✓ | ✓ | ✗ | `rx7600-8g` |
| gfx1200/1201 | RX 9070 XT (RDNA4) | 16GB | ✓ | ✓ | ✗ | `rx9070xt-16g` |
| gfx1103/115x | (APU) (Phoenix/Hawk Point) | shared | partial | ✗ | ✗ | `(APU)-2g` |
| gfx803 | Fiji / Polaris (pre-RDNA) | ≤8GB | ✗ | ✗ | ✗ | — |

notes:
- **FP8** is gated to the CDNA3 MI300 family (`gfx940`/`gfx941`/`gfx942`/`gfx950`)
  only. consumer RDNA cards (gfx1100, gfx1200) have no working native FP8 in
  current ROCm wheels — `--dtype fp8` falls back to BF16 with a warning there.
- **flash-attn** is gated to CDNA `gfx908+` and RDNA2+ `gfx1030+`. older archs
  (gfx900/MI25, gfx803, gfx1010/RDNA1) have no flash-attn ROCm kernels.
- **BF16** on gfx900 (MI25) and gfx803 is not supported by the hardware; those
  presets use FP16 instead.
- archs marked "✗" for a feature simply make the corresponding flag a no-op
  with a warning — they don't prevent the run.

## quickstart

verify your install and GPU detection in 30 seconds — no model or dataset
needed, every self-test is CPU-only:

```bash
python3 train_cpt.py --selftest && python3 generate.py --selftest && pytest tests/ -q
```

your first real training run (cpt on a local JSONL cache):

```bash
python3 train_cpt.py --model ./checkpoints/base_expanded_15b \
    --cpt-cache ./cpt_cache/cache.jsonl --cpt \
    --save ./checkpoints/model_cpt_1 \
    --iters 1000 --batch 4 --lr 5e-7 --max-seq-len 2048
```

then generate from the trained checkpoint:

```bash
python3 generate.py --model ./checkpoints/model_cpt_1 \
    --flash-attn --dtype bf16
```

## package layout

the repo ships four importable packages alongside the CLI tools:

| package | purpose | used by |
|---|---|---|
| `backends/` | device abstraction (ROCm, CPU). maps `torch.cuda` namespace, arch detection, capability gates (FP8, flash-attn, BF16). | benchmark, compress_model, generate, serve, tensor_parallel |
| `models/` | model-family registry (Llama, Gemma, phi3, Falcon, GPT-2, etc.). maps architecture-specific tensor suffixes and config layouts. | expand_model, mtp_head, tests |
| `runtime/` | runtime capability probing. runs a tiny `torch._scaled_mm` / `flash_attn_func` to verify fp8/flash-attn actually work, not just that the import succeeded. | benchmark, compress_model, generate, serve, tensor_parallel |
| `config/` | recipe/preset system. toml/yaml recipe files + hardware presets (mi300x-80g, rx7900-24g, etc.). | generate, mtp_head, models |

## `prune_vocab.py` — shrink a tokenizer you don't need in full

a Gemma-4 tokenizer ships vocabulary for scripts you may never see — cjk,
cyrillic, arabic, devanagari, mongolian, a long tail of accented latin. if
your use case doesn't need all of that, `prune_vocab.py` drops those entries
by a character-script heuristic, remaps every surviving token to a
contiguous new ID space, and filters the BPE merge table to match. that
part — the classification and the vocab/merge surgery — only ever looks at
token strings and `tokenizer.json`; there's nothing Gemma-specific in it, so
it runs the same way against any tokenizer.

the `config.json` side is where the model-family specifics live, and
they're flag-driven rather than hardcoded. some Gemma-4 configs store
`vocab_size` in two places — a top-level field and a nested one — and
missing either one silently reverts the vocab size at load time; this
script fixes both by default (`--vocab-size-paths` if your own config nests
it somewhere else). a second, narrower fix renames
`model_type: "gemma4_unified"` to `"gemma4"` when a checkpoint's
`config.json` uses the older string but the installed `transformers`
registers `Gemma4Config` under the shorter name — it only fires on that
exact match, so it's a no-op against any other model family's config.
useful on its own any time you want a smaller embedding table without
retraining the tokenizer from scratch.

```
python3 prune_vocab.py --src <base_checkpoint> --dst <pruned_checkpoint>
```

## `prune_embeddings_torch.py` — apply that vocab cut to the actual weights

dropping tokenizer entries doesn't shrink anything until the model's actual
weights follow. this script takes the ID remap the tool above produces and
slices the embedding tensor down to match, handling both sharded (with an
`index.json`) and single-file checkpoints — it rewrites only the shard that
changed and copies the rest through untouched, rather than reserializing
weights it didn't need to touch. which tensor gets sliced is a `--embed-key`
flag (defaults to the gemma-4-family key,
`model.language_model.embed_tokens.weight`); everything past that lookup —
reading one named tensor out of the state dict, slicing its rows, writing
it back — is a plain key lookup and tensor slice with no architecture-specific
logic. point `--embed-key` at whatever your own checkpoint's safetensors
header actually calls its embedding weight (e.g. plain
`model.embed_tokens.weight` on many non-gemma architectures) and it works
the same way. useful standalone any time you've already got a vocab remap
and just need the tensor surgery.

```
python3 prune_embeddings_torch.py --src <base_checkpoint> --dst <pruned_checkpoint>
```

## `expand_model.py` — grow a model's width and depth without retraining from scratch

the opposite problem: instead of shrinking a checkpoint, grow it. this
widens the mlp intermediate dimension and duplicates decoder layers to
increase parameter count from an existing checkpoint, and it uses two
different init strategies depending on what's actually being added. new
width columns get an **orthogonal-qr init**, because they need a real,
non-conflicting gradient signal from step one — zero-init would leave them
starved. newly duplicated layers get **zero-init on their output
projections only**, which makes the insertion a true no-op: the layer runs
a real forward pass, but contributes nothing to the residual stream until
training turns it on.

there's also an optional GQA fix for full-attention layers that ship with a
single shared KV head and no separate `v_proj` at all — worth applying when
kv-cache size isn't your actual memory bottleneck, since the compression is
otherwise just trading away model quality for a saving you don't need.
before rewriting anything, it checks the loaded checkpoint's real tensors —
does a `v_proj` key actually exist for these layers (it shouldn't, if the
fix applies), does `k_proj`'s real shape agree with what the config's
kv-head count claims, does the config even carry a resolvable `head_dim` at
all — and skips the pass cleanly with a specific reason logged if any check
fails, instead of running anyway and either crashing on a shape mismatch or
silently overwriting a real, already-trained v projection on an
architecture that has one. `--force-gqa-fix` overrides a failed layout
check for the case where you've verified by hand that the fix is still
correct; it does not override "there's no head_dim to compute a shape
from at all," which fails with a clear error instead of crashing deeper in
the tensor arithmetic.

uses PyTorch + numpy + safetensors (no apple-silicon-only MLX dependency).
the width/depth expansion logic and the tensor-key *prefix* are both
parameterized. the tensor-key *suffixes*
(`gate_proj`/`up_proj`/`down_proj`, `q_proj`/`k_proj`/`v_proj`/`o_proj`) are
not parameterized because they're shared by most Llama-derived decoder
architectures already (see the intro above); on an architecture with
different suffixes (fused-qkv models like GPT-2, Phi-3, Falcon, MPT, BLOOM),
retargeting needs the submodule key edits noted in the module docstring, not
just a flag.

```
python3 expand_model.py --src <pruned_checkpoint> --dst <expanded_checkpoint>
```

**amd-specific note:** it uses `numpy.linalg.qr`, not `torch.linalg.qr`, for
the orthogonal constructions — this ROCm PyTorch build has no lapack support
for CPU tensors, so `torch.linalg.qr` on CPU raises directly, not
approximately, not sometimes. swap it if your build has working cpu-tensor
qr; this repo keeps numpy because it's what actually ran.

## `mtp_head.py` — add a multi-token-prediction head

standalone tool that appends real mtp modules to an expanded checkpoint,
following the **deepseek-v3 mtp pattern**: per depth, an RMSNorm + a
`2*hidden → hidden` projection (orthogonally initialized) + one transformer
block **cloned from the last real decoder layer** (real pretrained weights,
not fresh init) + a final rmsnorm. the weights are written as a safetensors
shard and merged into the checkpoint's index, and `config.json` is updated
with `mtp_depths` / `mtp_loss_weight` / `auto_map`.

**modeling code:** `modeling_custom.py` (repo root) implements a complete
`CustomForCausalLM` that loads these weights with zero missing/unexpected keys
and runs the real mtp training loss: target shifting (each depth predicts
`input_ids` shifted by `depth+1`), weighted loss sum
(`base_loss + mtp_loss_weight * sum(per_depth_loss)`), and exposes
`mtp_logits`/`mtp_hidden_states` for inference. the mtp loss helpers
(`_shift_labels`, `_compute_mtp_total_loss`) are self-contained in the file
(so it works when copied alongside a checkpoint outside the repo root).
copy it alongside the checkpoint `mtp_head.py` writes (config.json's
`auto_map` already points at it). it consumes the keys `mtp_head.py`
documents: `model.mtp_layers.{i}.enorm.weight`, `.eh_proj.weight`,
`.block.<suffix>`, `.lnorm.weight`, `model.mtp_layers.norm.weight` (the shared
final norm — note the key lives under `mtp_layers`, not a separate `mtp`
prefix). the base class is resolved at import time, trying `Gemma4ForCausalLM`
first (this repo's target), then Gemma3, Gemma2, Qwen2, Phi3, Llama.

```
python3 mtp_head.py --src <expanded_checkpoint> --dst <mtp_checkpoint>
```

## `train_cpt.py` — continued pretraining, single GPU

the cuda/rocm training loop, and the standalone entry point for training any
checkpoint — pruned, expanded, or neither. it handles layer-window
freeze/unfreeze (full-model training when VRAM allows, partial-layer
windowing when it doesn't), gradient checkpointing, an 8-bit-adam-with-adamw-
fallback optimizer, async local-disk checkpointing (opt-in via
`--async-checkpoint`, off by default), a local-jsonl data/cache mode, and a
clean SIGTERM-triggered checkpoint-and-exit.

```
python3 train_cpt.py --model <checkpoint> --data <jsonl_dir_or_file> --save <out_dir> --batch 1
```

optimizer construction, async checkpoint writes, the optimizer-type resume
guard, and local-cache data streaming each live in their own standalone
module (see [standalone utilities](#standalone-utilities) below);
`train_cpt.py` imports and calls them rather than duplicating the logic.

### amd-specific optimizations

`train_cpt.py` supports several amd-rocm-specific optimizations, each behind
a CLI flag. `--flash-attn`, `--dtype fp8`, and `--compile` fall back to the
default path (BF16, eager, standard attention) if their dependency isn't
installed; `--ddp` and `--profile` are infrastructure flags that either run
or don't, based on whether you pass them. the relative speedups quoted below
for flash-attn/fp8/compile are the figures generally reported for these
techniques on modern accelerators — measuring the actual multiplier on your
own card and workload is what [`benchmark.py`](#benchmarkpy--measure-throughput-and-vram-across-configs)
is for:

- **`--flash-attn`** — flash attention 2. reduces attention VRAM from
  `O(seqlen²)` to `O(seqlen)`, which is the mechanism that speeds up
  long-context training. on ROCm, upstream `flash-attn` does not build: use
  the ROCm fork ([github.com/rocm/flash-attention](https://github.com/ROCm/flash-attention))
  or its wheels. on CUDA, upstream `pip install flash-attn
  --no-build-isolation` works. falls back to standard attention with a
  warning if not installed; the run then prints which attention
  implementation actually resolved (`attention implementation: ...`).
- **`--pad-free`** — padding-free flattened batches for `--cpt` runs with
  FA2 live. documents are concatenated into one `[1, total]` row with
  per-document `position_id` resets and **no** `attention_mask`, which is
  exactly the input transformers' FA2 varlen path needs: it derives
  `cu_seqlens` from the resets, so every document attends only to itself
  and no padding token is ever computed. this is what `--pack` wanted to
  be — `--pack` keeps `[B, T]` rows, which FA2 treats per-row, so
  documents bleed across boundaries inside each row. `--pad-free`
  refuses to start unless FA2 resolved live, because sdpa/eager on a
  flattened row would attend across everything. document seams are
  label-masked (`-100` on each document's first token) so no
  cross-document next-token prediction is trained. the token budget per
  step is `batch × max-seq-len`, same as the padded equivalent.
- **`--no-liger`** — disable Liger kernel (on by default when installed).
  Liger provides fused RMSNorm + RoPE + SwiGLU + cross-entropy, avoiding the
  full `[B,T,V]` logits materialization (~1GB for a 15b model). this is a
  ~15-30% throughput win and a large peak-vram reduction. soft-fails to stock
  kernels with a warning if `liger-kernel` isn't installed (`pip install
  liger-kernel`). applied per model family (Gemma, Llama, Qwen, mistral, phi).
- **`--dtype fp8`** — FP8 training via `torchao`'s `Float8Linear`
  (`float8_e4m3fn`). native FP8 compute is available on the CDNA3 MI300
  family: `gfx940` (MI300A), `gfx941` (MI325X), `gfx942` (MI300X), and the
  upcoming `gfx950` (mi350). a runtime capability gate
  (`backends/rocm.py::supports_fp8`) checks the arch and gracefully falls back
  to BF16 with a warning on any card outside that set — including consumer
  radeon (gfx1100 / RX 7900 XTX, gfx1200 / RX 9070 XT), which have no FP8
  units in current rocm. so `--dtype fp8` is safe to pass on any AMD card; it
  just skips FP8 on unsupported hardware. falls back to BF16 if `torchao` is
  missing.
- **`--compile`** — `torch.compile()` with ROCm's inductor backend for kernel
  fusion + graph optimization. first few steps are slower (compilation), then
  faster. falls back to eager mode if compilation fails. with `--pack` (fixed
  sequence lengths), `dynamic=False` is used to avoid recompilation thrash;
  without `--pack`, dynamic shapes are enabled so variable-length inputs work.
- **`--compile-mode <mode>`** — selects the `torch.compile` mode: `default`,
  `reduce-overhead`, or `max-autotune` (default). `max-autotune` spends more
  time upfront autotuning but yields the best steady-state ROCm throughput;
  `reduce-overhead` is better for small models or short runs. ignored unless
  `--compile` is set.
- **`--profile <dir>`** — `torch.profiler` trace (viewable in
  `chrome://tracing` or Perfetto) including ROCm/HIP kernel launches. for
  kernel-level profiling beyond torch.profiler, wrap the run with
  `rocprof --stats python3 train_cpt.py ...`.
- **`--hip-alloc-conf`** — sets `PYTORCH_HIP_ALLOC_CONF` (default
  `expandable_segments:True`) to prevent the caching allocator fragmentation
  that causes phantom ooms on long runs. `expandable_segments` grows arena
  segments on demand — dramatically reduces the "20GB free but OOM on 2GB"
  failures on large-buffer workloads. handled by `rocm_env.py` alongside the
  gfx override.
- **`--ddp`** — multi-gpu training via `torch.distributed` +
  `DistributedDataParallel`. launch with `torchrun --nproc_per_node=n
  train_cpt.py --ddp ...`. only rank 0 writes checkpoints/logs and runs
  held-out eval; all ranks participate in gradient all-reduce. rank 0's
  checkpoint and eval calls unwrap the DDP wrapper before running (see
  `unwrap_ddp()`), so those rank-0-only forward passes never trigger a
  collective that other ranks would need to join. developed and its logic
  verified on a single GPU plus a CPU-only multi-process
  `torch.distributed` harness (no real multi-gpu ROCm cluster in the loop);
  run your own convergence check the first time you point it at a real
  multi-gpu box.
- **`--fsdp`** — multi-gpu training via `FullyShardedDataParallel` (FSDP).
  unlike `--ddp` (which replicates the full model on every GPU), FSDP
  **shards** params + grads + optimizer state across GPUs — so a model too
  large for one MI300X (e.g. a 27b+ model) can be trained across a node of
  them. FSDP also avoids the `find_unused_parameters=True` hazard that `--ddp`
  hits with windowed `--start`/`--end` freezing (FSDP handles frozen params
  natively). launch with `torchrun --nproc_per_node=n train_cpt.py --fsdp
  ...`. checkpoint saving gathers the full (unsharded) state dict to rank 0
  via `FSDP.state_dict_type(..., FULL_STATE_DICT)` before writing, so saved
  checkpoints are standard HF format and loadable on a single gpu. use
  `--sharding-strategy` to control the shard granularity:
  - `full` (default, `FULL_SHARD`): shards params+grads+optimizer state.
    maximum memory savings, most communication.
  - `shard-grad-op` (`SHARD_GRAD_OP`): shards grads+optimizer state only;
    params stay replicated. less comm overhead, more memory.
  - `no-shard` (`NO_SHARD`): equivalent to ddp.
  
  multi-node launch (FSDP or DDP):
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
  class, so you don't hand-tune per-card. see the
  [supported AMD hardware](#supported-amd-hardware) table above for the full
  list (`cpu`, `rx6800-16g`, `rx7900xtx-24g`, `rx9070xt-16g`, `mi300x-80g`,
  `mi300x-192g`, `MI250-64g`, `MI25-16g`, `(APU)-2g`, ...). explicit CLI flags
  always override the preset, so `--preset rx7900xtx-24g --batch 2` uses
  batch=2 and the preset's other defaults.
- **`--config <path>`** — load a TOML or YAML recipe file of overrides
  (applied under CLI flags, like `--preset`). supports `extends =
  "other.toml"` inheritance. useful for checked-in per-experiment configs.
- **`--accum N`** (alias `--gradient-accumulation-steps`) — accumulate
  gradients over `N` micro-batches of size `--batch` before each optimizer
  step, giving an effective batch size of `batch * accum` without the extra
  VRAM a literally-larger `--batch` would need. each micro-batch's loss is
  divided by `N` before `backward()`, so the accumulated gradient matches
  what a real batch of size `batch * accum` would produce. default `1` (no
  accumulation). under `--ddp` or `--fsdp`, the non-final micro-batches run
  inside `model.no_sync()`, so only the last micro-batch's backward triggers
  the gradient sync (all-reduce for DDP, reduce-scatter+all-gather for FSDP)
  — `N` micro-batches cost one sync, not `N`.

these flags compose (`--fsdp --flash-attn --dtype fp8 --compile` on a
multi-gpu MI300X box); `benchmark.py` is the way to measure what that
combination actually gets you on your own hardware before committing a long
run to it.

## `train_sft.py` — the sft-only name for `train_cpt.py`

`train_cpt.py` already does sft. it's the default mode — omit `--cpt` and you get chat-template tokenization
with assistant-turn-only loss masking (`build_sft_example()`, described
above). so why does a second file exist? purely so that scanning this
repo's file list — `ls`, a GitHub file browser, whatever — actually shows
both a cpt tool and an sft tool without making someone open `train_cpt.py`
and read its docstring to learn the two are the same file behind a flag.
that's the entire job of `train_sft.py`: a thin wrapper that rewrites its
own argv into the equivalent `train_cpt.py` invocation and calls
`train_cpt.main()` directly — no second training loop, no second copy of
`build_sft_example()`, nothing that could drift out of sync with the real
implementation. it also refuses `--cpt` outright with a clear error rather
than silently accepting it, since accepting it would defeat the point of a
separately-named sft entry point. every other `train_cpt.py` flag —
checkpointing, DDP, flash-attn, compile, FP8, gfx override — passes through
unchanged.

```
python3 train_sft.py --model <checkpoint> --data <jsonl_dir_or_file> --save <out_dir> --batch 1
```

`train_sft.py --selftest` runs its own argv-rewrite/refusal logic first,
then delegates straight to `train_cpt.py`'s real `self_test()` — so the
actual sft logic is tested exactly once, in exactly one place, same as it's
implemented.

## `catch_and_resume.sh` — keep a single-gpu run alive across crashes

`train_cpt.py` already self-resumes on its own — it checks for
`<save_dir>/training_state.pt` on startup, no `--resume` flag needed, just
re-run the same command and it picks up where it left off. what self-resume
alone doesn't give you is judgment about *whether* the checkpoint it's about
to resume from is actually good, and that's what this wraps around it: a
**loss-tagged checkpoint history** with rollback if the latest checkpoint's
loss spiked above the best one kept so far, a **bounded retry** for crashes
that keep happening at the same position (so a genuinely recurring bug
doesn't just retry silently forever, eating gpu-hours on a loop that was
never going to succeed), and a **stop-file** for requesting a clean shutdown
between attempts instead of having to reach for `kill -9`.

```
./catch_and_resume.sh
```

by default the supervisor runs `train_cpt.py` with `--cpt` (continued
pretraining). to supervise an sft run instead, set `MODE=sft`:

```
MODE=sft ./catch_and_resume.sh
```

this switches the launched script to `train_sft.py` and drops the `--cpt`
flag (sft uses its own builder). everything else — save/resume, async
checkpointing, loss-rollback, bounded retry — works identically for both
modes.

## `preprocess_data.py` — dedup, filter, and pack training data

the rest of this pipeline assumes your JSONL is already reasonably clean, and
that assumption doesn't hold for most real data sources. this is the tool
that gets it there before it ever reaches `train_cpt.py`: exact dedup (drops
rows whose text field is identical to one already seen — no fuzzy/minhash
dedup, on purpose. approximate dedup quality varies wildly by dataset, and a
false-positive drop silently throws away real training data with no way to
notice; if you need fuzzy dedup, run a dedicated tool like `datasketch`
upstream of this one), length filtering (`--min-chars`/`--max-chars` for a
fast tokenizer-free pass, or `--min-tokens`/`--max-tokens` if you'd rather
pay for exactness with a real `--tokenizer`), script filtering
(`--drop-scripts cjk,arabic,...`, reusing `prune_vocab.py`'s `classify()` —
the same character heuristic, not real language ID, so it catches distinctive
non-latin script characters and nothing more subtle than that), and sequence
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

guessing at batch size and sequence length on a new card wastes real
gpu-hours on trial and error. this tool replaces the guessing: it loads the
model, runs real forward + backward + optimizer-step iterations against
random input (dummy data, so no dataset needed — this measures the model
and the hardware, not what you feed it), and reports tokens/sec, peak VRAM,
and average step time. pass several configs in one invocation
(`batch=2,seqlen=1024,dtype=bf16;batch=4,seqlen=512,dtype=fp8`) and it prints
a comparison table, so "does FP8 actually help on this card" or "is
batch=4/seqlen=512 faster than batch=2/seqlen=1024 for the same token count"
become a five-minute measurement instead of a guess baked into a multi-day
run.

```
python3 benchmark.py --model ./checkpoints/base_expanded_15b \
    --configs "batch=2,seqlen=1024,dtype=bf16;batch=4,seqlen=512,dtype=fp8"
```

### generation benchmark (`--gen`)

for inference-focused metrics, `--gen` benchmarks generation throughput
instead of training. it measures **ttft** (time-to-first-token, PREFILL
latency), **tpot** (time-per-output-token, DECODE latency), total time, and
tokens/sec for a single prompt:

```
python3 benchmark.py --model ./checkpoints/base_expanded_15b --gen \
    --gen-prompt-len 2048 --gen-len 256
```

`--gen-batch N` decodes N sequences in parallel — what serving N concurrent
requests looks like. aggregate tokens/s scales with the batch; per-sequence
TPOT shows the serving cost. at batch 1 the streamer-based path is used;
batched runs time the batched prefill (ttft) and the full generate call
directly. on Apple silicon `--gen` runs the mlx path (mlx-lm's
`stream_generate`/`batch_generate`) — auto-detected, or force it with
`--backend mlx`.

### run history (`--save` / `--compare`)

a benchmark that prints and vanishes makes every claim anecdotal.
`--save` appends each run (config, tok/s, VRAM, timestamp, backend, arch)
to `.benchmark_history.jsonl`; `--compare` reads it back grouped by
config, oldest to newest, with the tok/s delta vs the previous run of the
same config — so driver updates, config changes, and new cards become
comparable measurements instead of anecdotes.

```
python3 benchmark.py --model ... --gen --save
python3 benchmark.py --compare
```

## `mem_autotune.py` — pick the freeze/checkpoint/batch config for you

`benchmark.py` measures configs you name; this one finds them. give it the
model and a vram budget, and it searches (freeze-window × gradient
checkpointing × batch) for the highest-throughput training config that
fits — an exponential batch probe with binary-search refinement per config,
OOM-caught and pruned, results ranked with the best marked:

```
python3 mem_autotune.py --model ./checkpoints/base_expanded_15b \
    --budget-gb 70 --seqlen 2048 --dtype bf16 \
    --freeze-windows "0.3,0.5,0.7,1.0" --ckpt "0,1"
```

freeze fractions follow `train_cpt.py`'s window semantics (the LAST fraction
of decoder layers trains; embeddings and lm head stay frozen). the search
core is device-agnostic and unit-tested (`--selftest` drives it with a
synthetic measurer — no model or gpu needed); the real measurer uses the
trainer's own step loop and optimizer path. memory accounting is exact on
cuda/rocm; mps/cpu results are best-effort (no allocator peak api).

### `--dry-run` — predict before you run

an analytical memory model (weights + grads + optimizer state + activations,
derived from the model config) ranks every freeze/checkpoint/batch config
**without loading the model or touching a gpu**:

```
python3 mem_autotune.py --model ./checkpoints/base_expanded_15b \
    --budget-gb 70 --dry-run --freeze-windows "0.3,0.5,0.7,1.0"
```

pass `--calibrate-gb <a real measured peak from a prior run>` and the
activation term gets fitted to your actual card, turning the prediction
from a ranking into a number you can trust. the model is hand-pinned in
the selftest (7B bf16: 13.0 weights + 13.0 grads + 13.0 optim + activations
≈ 44 GB at batch 1 / seqlen 2048, before the activation scale).

## `generate.py` — streaming inference from a trained checkpoint

training produces a checkpoint; this is what actually talks to it. it loads
a checkpoint the same way `train_cpt.py` does, then generates with a real
`TextIteratorStreamer` so tokens print as they're produced instead of all at
once at the end of a potentially long generation — worth calling out because
`TextIteratorStreamer` doesn't stream on its own; it just pushes decoded text
onto a queue as `generate()` produces it, and something still has to run
`generate()` on a background thread while the main thread drains that queue,
or nothing prints until generation is already finished and the streamer's
already seen the whole response go by unread. this runs the same
amd-specific flags as `train_cpt.py` (`--flash-attn`, `--dtype fp8`,
`--compile`, `--gfx-override`, `--hip-alloc-conf`), so the "runs on any
rocm-capable AMD GPU" claim carries over to inference, not just training.
kv-cache is on by default here — the opposite of training's
`use_cache=False` — because generation without a cache is the one case where
that would actually cost you real wall-clock time, recomputing every prior
token's attention on every new token. interactive mode (type prompts,
ctrl+d to exit) or batch mode (`--input prompts.txt`, one prompt per line).

inference optimization flags:

- **`--compile`** — `torch.compile()` the model. on mi300-class (gfx94x),
  auto-selects `mode="reduce-overhead"` (HIP graph capture of the DECODE step,
  1.5-3× tpot improvement); on RDNA consumer cards, uses `mode="max-autotune"`.
  a 1-token warmup forward captures the DECODE shape for cudagraph.
- **`--static-cache`** — use HF `StaticCache` (pre-allocated KV tensors) instead
  of dynamic allocation. pairs with `--compile --compile-mode reduce-overhead`
  for HIP graph capture. only works for single-prompt generation (interactive
  mode); auto-disabled in `--input` batch mode (variable prompt lengths break
  the pre-allocated shape).
- **`--speculative`** — request speculative decoding via the model's mtp head.
  **not yet implemented** (the mtp head isn't a standalone module; HF's
  `generate()` needs a separate `assistant_model`). the flag is accepted and
  prints an honest "not yet implemented" note. standard decoding is used.
- **batched generation** — when `--input` has multiple prompts, they're
  processed in a single batched forward pass (left-padded) instead of
  sequentially, giving 2-4× throughput for multi-prompt inference.

```
python3 generate.py --model ./checkpoints/model_cpt_1 --flash-attn --dtype fp8
python3 generate.py --model ./checkpoints/model_cpt_1 --compile --static-cache
python3 generate.py --model ./checkpoints/model_cpt_1 --input prompts.txt
```

## `compress_model.py` — quantize any model (int8/int4/fp8)

takes any huggingface-format checkpoint and produces a quantized version using
torchao. supports INT8 (~2x smaller, negligible loss), INT4 (~4x smaller,
minimal loss), and FP8 (~2x smaller, best on AMD CDNA3+: MI300X/MI300A/MI325X/MI350).
all three work on any AMD card — the weights are dequantized to BF16 for the
matmul, so no special hardware is required (FP8 gets native-speed matmuls on
the MI300 family, but still works on everything else). auto-detects nested
(Gemma-4) vs flat (llama/mistral/qwen) config layouts.

```
python3 compress_model.py --src ./checkpoints/base_15b --dst ./checkpoints/base_15b_int4
```

## `evaluate.py` — batch perplexity evaluation

computes mean cross-entropy loss, perplexity, and bits/token on a JSONL
dataset (each line needs a `"text"` field) or a plain-text file (documents
split on blank lines) using a trained checkpoint. malformed lines are
skipped with a warning instead of crashing. uses `torch.inference_mode()`
and passes `attention_mask` so padded positions don't skew the loss, and
only the SHIFTED targets are counted (each document's first token has no
context and is never scored). documents longer than `--seq-length` are
scored in half-overlapping windows with each token counted exactly once.
supports all dtypes (fp32/fp16/bf16/fp8) via the shared `runtime.DTYPE_MAP`
+ `resolve_dtype`, with FP8 falling back to BF16 on hardware without native
fp8. honors `--gfx-override`/`--hip-alloc-conf` for consumer AMD cards, same
as `generate.py`.

backends: rocm/cuda (torch), and **mlx** — on Apple silicon the eval runs
natively through mlx-lm (`--backend mlx`, or just let auto-detection pick
it). the mlx path loads mlx-format checkpoints (`mlx_lm convert` converts a
torch checkpoint) and the selftest proves the two paths agree: same
weights, same scoring, perplexities matching to fp32 tolerance.

```
python3 evaluate.py --model ./checkpoints/model_cpt_1 --data eval.jsonl --batch-size 4
python3 evaluate.py --model ./mlx_ckpt --data corpus.txt --backend mlx
```

### eval history (`--save` / `--compare`)

the same deal as benchmark.py's run history, tuned to the question this
tool exists for: `--save` appends each eval (model, ppl, bits/token,
tokens, backend) to `.eval_history.jsonl`, and `--compare` prints them
grouped by model, oldest to newest, with the ppl delta vs the previous
entry of the same model. evaluate the base checkpoint once, evaluate
after CPT with `--save`, and "did training help" is a one-line diff:

```
python3 evaluate.py --model ./base --data eval.jsonl --save
python3 evaluate.py --model ./checkpoints/model_cpt_1 --data eval.jsonl --save
python3 evaluate.py --compare
```

## `lr_find.py` — learning-rate range test

the LR that train_cpt.py defaults to is a starting point, not a law. this
runs the classic range test (Smith 2015) against real training steps: the
LR multiplies every step from `--lr-min` to `--lr-max`, the loss curve is
printed per step, and the recommended range is the LR where the smoothed
loss descends steepest — read as "start below this". supports all four
backends (rocm/cuda/cpu via the trainer's own optimizer path, mlx via
mlx-lm with the same last-fraction freeze window).

```
python3 lr_find.py --model ./checkpoints/base_expanded_15b --data ./data/cpt.jsonl \
    --seq-len 2048 --freeze-frac 1.0 --lr-min 1e-7 --lr-max 1e-2 --steps 60
```

## `export_gguf.py` — export to GGUF for llama.cpp

thin wrapper around llama.cpp's `convert_hf_to_gguf.py`. auto-detects the
convert script in common locations; if not found, prints the exact command to
run manually. supports all GGUF quant types (`--outtype f16`, `q4_k_m`,
`q8_0`, ...).

```
python3 export_gguf.py --src ./checkpoints/model --dst model.gguf --outtype q4_k_m
```

## `export_onnx.py` — export to ONNX

exports the base model (not mtp modules) to ONNX for inference runtimes that
consume it. supports fp32/fp16/bf16/fp8 (FP8 loads BF16, matching the rest of
the toolkit). dynamic batch + sequence axes so the exported graph isn't
locked to one input shape.

```
python3 export_onnx.py --src ./checkpoints/model --dst model.onnx --dtype bf16
```

## `export_safetensors.py` — consolidate sharded checkpoints

merges a sharded checkpoint (`model.safetensors.index.json` + multiple shards)
into a single `model.safetensors` file. copies all non-weight files
(config.json, tokenizer, chat_template, etc.) from the source so the output
directory is loadable via `from_pretrained` on its own. optional
`--max-shard-bytes` re-shards to a target size.

```
python3 export_safetensors.py --src ./checkpoints/model_sharded --dst ./checkpoints/model_consolidated
```

### `train_cpt.py` flag reference

| flag | default | fallback | notes |
|---|---|---|---|
| `--flash-attn` | off | standard attention | requires `flash-attn` built for ROCm |
| `--dtype fp8` | BF16 | BF16 (with warning) | runtime gfx94x gate; needs `torchao` |
| `--compile` | off | eager mode | `--compile-mode` selects mode |
| `--compile-mode` | max-autotune | — | `default`/`reduce-overhead`/`max-autotune` |
| `--ddp` | off | — | launch via `torchrun --nproc_per_node=N` |
| `--fsdp` | off | — | shards params across ranks; `--ddp` mutually exclusive |
| `--sharding-strategy` | full | — | `full`/`shard-grad-op`/`no-shard` (FSDP only) |
| `--accum N` | 1 | — | effective batch = `batch * accum * world_size` |
| `--hip-alloc-conf` | expandable_segments:true | — | `PYTORCH_HIP_ALLOC_CONF` value |
| `--gfx-override` | auto-detect | — | force `HSA_OVERRIDE_GFX_VERSION` |
| `--profile <dir>` | off | — | `torch.profiler` trace (perfetto) |

## `tensor_parallel.py` — auto-detect multi-gpu, run with pipeline parallelism

detects how many AMD GPUs are available and distributes the model across them
using an explicit, layer-balanced device map (pipeline parallelism — different
layers on different GPUs, with activations passed between them). on a node of
identical GPUs (e.g. 8x MI300X), this balanced split is better than HF's
`device_map="auto"` greedy memory fit, which can leave one GPU underloaded and
another holding the lm head + embeddings + last layers (a large pipeline
bubble). use `--device-map auto` to fall back to HF's automatic assignment, or
`--device-map single` to force single-gpu. if only 1 GPU is detected, falls
back to single-gpu generation automatically. supports interactive prompts or
batch mode (`--input prompts.txt`), flash attention (`--flash-attn`), and
streaming token-by-token output. uses `rocm_env.setup_rocm_env()` for the gfx
override, so the "every AMD device" gfx-override auto-detection carries over.

```
python3 tensor_parallel.py --model ./checkpoints/base_15b
```

## `smart_hipify.py` — intelligent CUDA→HIP converter

smarter than AMD's stock `hipify-perl`. does the same API name substitutions
(`cudaMalloc`→`hipMalloc`, etc.) but also: detects CUDA library calls
(cublas/cudnn/cusparse) that have no drop-in HIP equivalent and flags them with
`/* HIPIFY: TODO */` comments instead of silently producing broken code; auto-adds
`#include <hip/hip_runtime.h>`; warns about CUDA headers with no HIP mapping;
counts `__global__` kernels; and produces a full diff-style report of every
change. the "smart" part is being honest about what can and can't be automated.

```
python3 smart_hipify.py --src kernel.cu --dst kernel.cpp
python3 smart_hipify.py --src ./cuda_project/ --dst ./hip_project/ --recursive
```

## standalone utilities

four of these back `train_cpt.py` directly and are independently useful on
their own merits: optimizer construction, async checkpoint writes, the
optimizer-type resume guard, and local-cache data streaming. a fifth,
`oom_guard.sh`, is a memory-safety guard whose poll/warn/kill pattern is generic (the implementation uses Linux `/proc/meminfo` and ROCm's `rocm-smi`).

**`bnb_optimizer.py`** exists because "which optimizer did this run
actually get" turns out to matter a lot on a single GPU, and it's not a
question you want answered differently by two copies of the same
try/except scattered across two scripts. it tries bitsandbytes' 8-bit Adam
first — each moment buffer (first and second) at roughly 1 byte/param vs
FP32 AdamW's 4 bytes/param/moment (a ~4x reduction in total optimizer state:
2 moments × 1 byte = 2 bytes/param for 8-bit vs 2 × 4 = 8 bytes/param for
FP32), which is the difference between
comfortably fitting a large model plus its optimizer state on an 80GB+ card
and being one missing pip install away from an OOM. if bitsandbytes isn't
importable, it falls back to plain `torch.optim.AdamW` with an explicit
warning. the fallback's failure mode isn't a crash at step 0 — it's an OOM
dozens of iterations in, once the
roughly 4x-larger optimizer state has actually finished allocating across
all the trainable params. that delay is exactly what makes it confusing to
debug if you don't already know to check for a silently-missing
bitsandbytes install first. `build_optimizer(model, lr, weight_decay)`
returns both the optimizer and which kind it built, so a caller can log the
decision instead of discovering it three ooms later.

```python
from bnb_optimizer import build_optimizer
optimizer, kind = build_optimizer(trainable_params, lr=8e-7, weight_decay=0.01)
```

**`async_checkpoint.py`** is the background-thread checkpoint writer used by
`train_cpt.py`. serializing tens of GB to a possibly-slow disk or nfs mount
is slow, and there's no reason the GPU should sit idle waiting for it. the
class splits the work into two phases — a synchronous GPU-to-CPU snapshot
(brief, and it has to be synchronous, because the GPU tensors are about to
be mutated by the very next training step), followed by an asynchronous
disk write that only ever touches the CPU copy and is safe to run
concurrently with several more training steps. it's bounded to one in-flight
write at a time — `save()` will block on any still-running previous write
before starting a new snapshot — which trades an occasional wait for a hard
guarantee against unbounded CPU-RAM growth if writes ever fall behind the
checkpoint interval. it writes to local disk only, atomically (temp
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
running for days unattended. the idea has two halves. the write side reads
from *any* Python generator — not just a specific HF dataset pipeline — and
durably materializes it to a local JSONL file, incrementally, with periodic
flushing, and it stops early and cleanly if the source generator raises
partway through, rather than losing the entire capture to one exception at
row 300,000 of a 500,000-row target. the read side loads that finished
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
shows up. loading a checkpoint's optimizer state into a different optimizer
class than the one that saved it isn't "ignored, harmless." it's been
observed to silently accept the mismatched state and inflate GPU memory
well past what the current optimizer actually needs, and then OOM on the
very first forward pass of the resumed run — which means the failure
doesn't happen at load time, when you'd notice it immediately, but a step
later, minutes into a run you thought had already resumed cleanly. the
realistic way this happens here: you resume without bitsandbytes installed
after training with it, or the reverse (see `bnb_optimizer.py` above).
`check_optimizer_compat()` compares the saved and current optimizer class
names and, on any mismatch, says so and recommends skipping the
optimizer-state load entirely — restart momentum fresh, keep the step
count. losing Adam's momentum on a switch is a known, bounded cost. silent
memory corruption is not, and that's the whole reason this exists as its
own guarded decision instead of an assumption baked into the resume path.

```python
from optimizer_compat_guard import check_optimizer_compat
ok, message = check_optimizer_compat(saved_optimizer_type, current_optimizer_type)
```

**`oom_guard.sh`** started as a mac/metal script written the day a kernel
panic actually happened: concurrent gpu-memory pressure from two processes
sharing one card corrupted the driver's memory refcounting badly enough to
take the whole kernel down. the fix wasn't clever — poll free memory every
30 seconds, log a warning once it gets tight, and if it crosses a harder
emergency threshold, send SIGTERM to the training process so it dies
*before* the os or driver reaches an unrecoverable state, not after. that
pattern doesn't care what os or GPU vendor is underneath it, so this port
swaps the mac-only `top -l 1` memory parsing for a read of Linux's
`/proc/meminfo` (`MemAvailable`, which already accounts for reclaimable
cache — a better number than raw free memory for deciding whether the
kernel is actually under pressure), which is the realistic target for an
AMD ROCm training server. it now also polls **GPU VRAM** via
`rocm-smi --showmeminfo vram` (the failure mode that actually matters for
GPU training — system-ram polling alone can't see a VRAM OOM coming). it
parses rocm-smi's JSON output first (structured, robust) with a text-output
fallback, applies the same warn/emergency-threshold pattern as the
system-ram check, and degrades gracefully: if `rocm-smi` isn't on path or
parsing fails, it logs once and skips VRAM checks (keeps the system-ram
check working on non-rocm boxes) rather than crashing the guard. one
design note carried over unchanged from the original: if the process being
watched has no SIGTERM handler, this is a hard, immediate kill, not a
clean save, and that's intentional — the goal is to stop before memory
pressure causes real damage, not to guarantee graceful shutdown after the
fact. pair it with `train_cpt.py`, though, and you get the graceful case
for free: `train_cpt.py` installs its own SIGTERM handler that checkpoints
before exiting, so the two together behave as a real clean-save-then-exit
rather than a hard kill.

```
nohup bash oom_guard.sh <training_pid> [warn_free_mb] [emergency_free_mb] [poll_sec] [vram_warn_mb] [vram_emergency_mb] > oom_guard.log 2>&1 &
```

## `rocm_env.py` — AMD GPU arch detection + override

the single biggest blocker to running on "every AMD device": ROCm PyTorch
wheels are compiled for a handful of gfx architectures, and a card whose
arch isn't in that list (common on consumer RDNA1/2 cards, older
fiji/polaris) will import torch fine but fail at the first kernel launch
with "no kernel image is available for execution on the device." the fix is
to set `HSA_OVERRIDE_GFX_VERSION` to a compatible arch **before** the
PyTorch runtime initializes.

`rocm_env.py` does this automatically. `train_cpt.py` calls
`setup_rocm_env()` at startup (before `import torch`); it probes the GPU's
gfx arch via `rocm-smi` or `/sys/class/kfd`, compares against torch's
compiled-in arch list, and overrides only if the detected arch isn't
already supported — picking the closest same-family (`gfxNN`) arch that is
in the list. if no family match exists, it warns loudly and doesn't
override (a wrong cross-family override can cause silent numerical errors).
you can force a specific value with `--gfx-override gfx1100`.

```python
from rocm_env import setup_rocm_env
setup_rocm_env()          # auto-detect + override if needed
import torch              # safe to import now
```

standalone (CLI + self-test, no GPU required):
```
python3 rocm_env.py --selftest
python3 rocm_env.py --gfx-override gfx1100
```

## `pretokenize.py` — offline tokenization cache

pre-tokenizes JSONL data into sharded `.pt` files of ready-to-stack
`input_ids`/`labels` tensors, so the training loop can skip per-step
tokenization entirely (the biggest single-gpu throughput win for sft —
`build_sft_example` is o(n_turns²) in `apply_chat_template` calls). supports
sft (chat-template masking) and cpt (raw-text, no masking) modes.

```
python3 pretokenize.py --src ./data/train.jsonl --tokenizer ./checkpoints/base \
    --dst ./cpt_cache/tokenized --mode sft --shard-size 10000 --max-seq-len 2048
```

## `serve.py` — OpenAI-compatible inference server

an OpenAI-compatible fastapi server exposing `/v1/chat/completions` with SSE
streaming. loads a checkpoint with the same optimization flags as
`generate.py` (`--flash-attn`, `--dtype`, `--compile`). supports
`--static-cache` and `--speculative` (mtp head draft model). requires
`fastapi`, `uvicorn`, and `pydantic` (installed in the Docker image; listed
as optional in `requirements.txt`).

```
python3 serve.py --model ./checkpoints/model_cpt_1 --port 8000 --flash-attn
# Then: curl http://localhost:8000/v1/chat/completions ...
```

## `rocprof_trace.py` — AMD ROCprof profiling wrapper

wraps AMD's `rocprof --stats --hip-trace` and parses the resulting
`*.stats.csv` to report per-hip-kernel durations, GPU utilization, and hbm
bandwidth estimates. this is the tool an AMD engineer asks for first when a
training run is slower than expected — it gives the kernel-level breakdown
that `torch.profiler` cannot.

```
python3 rocprof_trace.py -- python3 train_cpt.py --model ... --iters 10
python3 rocprof_trace.py --report ./rocprof_output
```

## `vram_log.py` — VRAM time-series logger

a background process that polls `rocm-smi` + `torch.cuda.memory_allocated`
at a fixed interval and writes a csv time-series of per-gpu VRAM usage.
read-only sibling of `oom_guard.sh` — useful for post-hoc analysis of
when/why VRAM spiked during a training run.

```
nohup python3 vram_log.py --output vram.csv --interval 5 > vram_log.out 2>&1 &
```

## export tools

three thin wrappers for exporting a trained checkpoint to other formats:

- **`export_safetensors.py`** — consolidates a sharded checkpoint into a single
  `model.safetensors` file (useful for inference servers that expect one file).
- **`export_onnx.py`** — exports to ONNX format for cross-framework deployment.
- **`export_gguf.py`** — exports to GGUF format for `llama.cpp` / ollama.

```
python3 export_safetensors.py --src ./checkpoints/model_cpt_1 --dst ./model.safetensors
python3 export_onnx.py --src ./checkpoints/model_cpt_1 --dst ./model.onnx
python3 export_gguf.py --src ./checkpoints/model_cpt_1 --dst ./model.gguf
```

## tips

- **reinstall `bitsandbytes` explicitly on every fresh container.** it's easy
  to lose silently on a rebuild, and the failure mode isn't a crash at step 0
  — it's an OOM dozens of iterations in, once the ~4x-larger fallback AdamW
  optimizer state has fully allocated. check `train_cpt.py`'s `optimizer:`
  log line if a run ooms later than expected.
- **checkpointing is local-disk only, no cloud object store.** for
  cross-instance durability, sync the checkpoint directory out on your own
  schedule (a periodic rsync, say) — there's no in-process cloud upload.
- **`train_cpt.py`'s optional local-jsonl cache mode** (`--cpt-cache`) trains
  with zero network dependency once the cache is built, cycling it
  indefinitely — useful when live streaming depends on a network path you
  don't fully trust for a multi-day run.
- **resuming across a different optimizer type is guarded, not silently
  accepted.** loading FP32 AdamW state into a bitsandbytes adam8bit instance
  (or the reverse) inflates memory past what the current optimizer needs and
  ooms on the first forward pass. `train_cpt.py` checks the saved optimizer's
  class before loading (via `optimizer_compat_guard.py`) and skips the
  optimizer state — restarting momentum, keeping the step count — on a
  mismatch.
- **test both directions of the batch-size-vs-seqlen tradeoff.** attention's
  `O(seqlen²)` scaling means the same total tokens/step can use very
  different amounts of memory depending on how you split batch vs. sequence
  length — a smaller batch at a longer sequence length isn't automatically
  cheaper, or automatically more expensive, than the reverse. `benchmark.py`
  turns that comparison into a five-minute measurement instead of a guess
  baked into a multi-day run.
- **`TextIteratorStreamer` needs a background thread, or it prints nothing
  until generation finishes.** it only pushes decoded text onto a queue as
  `generate()` produces it; something has to drain that queue on a separate
  thread while `generate()` runs, or the "streaming" output arrives all at
  once at the end. `generate.py` runs `generate()` on a `threading.Thread`
  and iterates the streamer on the main thread.
- **`torchao`'s FP8 weight-only quantization API differs by version:** older
  releases expose a `float8_weight_only()` function; newer ones replaced it
  with a `Float8WeightOnlyConfig` class passed to `quantize_()`.
  `requirements.txt` pins `torchao>=0.5.0` with no upper bound, so either
  could be installed — `generate.py` tries the function
  first and falls back to the config class, so `--dtype fp8` works across
  that version range rather than only whichever API happened to be current
  when the code was written.

## troubleshooting

- **"no kernel image is available for execution on the device"** — your AMD
  GPU's gfx arch isn't in the torch wheel's compiled list. `train_cpt.py`
  calls `rocm_env.py` automatically; check its log line for what it detected
  and whether it set an override. if auto-detection didn't find a match,
  force one with `--gfx-override gfx1100` (substitute your closest family
  arch). see [`rocm_env.py`](#rocm_envpy--amd-gpu-arch-detection--override).
- **OOM dozens of steps in (not at step 0)** — almost always a silently
  missing `bitsandbytes`. the fallback to plain AdamW uses ~4x more optimizer
  memory; it allocates lazily across params, so the OOM hits later, not at
  load. check `train_cpt.py`'s `optimizer:` log line — if it says `AdamW`
  instead of `Adam8bit`, install bitsandbytes. the Dockerfile bakes it in.
- **optimizer mismatch on resume** — `train_cpt.py` logs whether it loaded or
  skipped the optimizer state. "skipped" means the saved and current optimizer
  classes differ (e.g. trained with bitsandbytes, resuming without it).
  momentum restarts fresh; the step count is preserved. this is intentional
  (see `optimizer_compat_guard.py`), not a bug.
- **vocab size silently reverts to 262144 on load** — some Gemma-4 configs
  store `vocab_size` in two places; `prune_vocab.py` fixes both by default
  (the default `--vocab-size-paths` covers both Gemma-4 locations). only pass
  `--vocab-size-paths` if your config nests `vocab_size` somewhere non-standard.
- **configuring `catch_and_resume.sh` for your own run** — copy
  `config.env.example` to `config.env` and edit the values there; the script
  sources it automatically rather than requiring edits to the script itself.
- **async checkpoint write failed** — `AsyncCheckpointer` captures
  background-thread exceptions and re-raises them on the next `save()` /
  `wait_for_pending()` call, so a failed write (disk full, nfs error) stops
  training with a real error instead of continuing checkpoint-less. the
  prior checkpoint is retained as `.prev` for recovery.
- **multi-gpu hang / "nccl communicator init" error** — ROCm's nccl (rccl)
  sometimes needs environment variables for multi-gpu to work on certain node
  topologies. if `--ddp` or `--fsdp` hangs at the first all-reduce:
  - `NCCL_SOCKET_IFNAME=hsn0` (or `eth0`, `ibs5` — the high-speed interface on
    your node; use `ip addr` to find it). without this nccl may pick a slow
    management interface and hang.
  - `NCCL_P2P_DISABLE=1` — disables peer-to-peer (xgmi) if it's flaky on
    your topology. slower but unblocks.
  - `NCCL_IB_DISABLE=1` — disables infiniband if present and problematic.
  - `NCCL_DEBUG=INFO` — logs nccl's topology discovery, useful for diagnosing.
  set these in the environment before `torchrun`:
  `NCCL_SOCKET_IFNAME=hsn0 torchrun --nproc_per_node=8 train_cpt.py --fsdp ...`

## testing

every tool ships a `--selftest` (CPU-only, no GPU needed). the pytest
suite in [`tests/`](tests/) covers the transformation tools
(`prune_vocab.py`, `prune_embeddings_torch.py`, `expand_model.py`) against
tiny synthetic checkpoints, and the two shell scripts
(`catch_and_resume.sh`, `oom_guard.sh`) against real substrate, not mocks:
[`tests/test_shell.py`](tests/test_shell.py) drives the supervisor with the
real `train_cpt.py` at tiny scale — a real 2-layer GPT-2 checkpoint, real
JSONL data, real optimizer steps and checkpoint writes, real sigkills
mid-run, real resume, a real data-regression rollback, real history
pruning. the OOM guard runs against real captured `/proc/meminfo` files
(one captured under genuine allocation pressure) and real captured
`rocm-smi` output from an instinct MI300, replayed through the guard's
documented `OOM_GUARD_MEMINFO` / `OOM_GUARD_ROCM_SMI` hooks into the same
`vram_parse.py` code it calls on real hardware — see
[`tests/fixtures/README.md`](tests/fixtures/README.md) for each fixture's
provenance. removing the old stubbed tests is what surfaced two real
bugs: the VRAM parser waited for a `VRAM Free Memory (B)` field rocm-smi
has never emitted (VRAM monitoring was a silent no-op on real hardware),
and the trainer's "full-model" default froze the embeddings and lm head.
CI (`.github/workflows/selftest.yml`) runs every selftest plus the full
pytest suite on every push/pr.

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
sft-logic test exists because there's no separate sft-logic implementation
to test.

`.gitignore` keeps the usual local-only noise (`.venv/`, `__pycache__/`,
`.pytest_cache/`, `.DS_Store`) and `config.env` specifically — the file
`catch_and_resume.sh` reads its real paths from, generated from
`config.env.example`, never meant to be committed since it'll have your
actual filesystem layout in it.

## requirements

see [`requirements.txt`](requirements.txt) for pinned versions, or use the
[`Dockerfile`](Dockerfile), which starts from a pinned rocm/pytorch base image
and installs the toolkit + its deps via `pip install -e .[train,infer,dev]`
(the image includes the toolkit itself at `/work`):

- `torch` (ROCm build for AMD GPUs — install from AMD's index, not pypi; it's
  deliberately not in `requirements.txt`)
- `safetensors`
- `numpy`
- `transformers==5.7.0` — a hard pin, not a suggestion: Gemma-4 support
  (`Gemma4Config` / `model_type="gemma4"`) doesn't exist at all in the `4.x`
  line and doesn't land until partway through the `5.x` line; `5.7.0` is the
  version confirmed to register it correctly. if you're on a different `5.x`
  version, check whether your `Gemma4Config` registers `model_type` as
  `"gemma4"` or `"gemma4_unified"` — `prune_vocab.py` handles that specific
  mismatch.
- `bitsandbytes` (8-bit Adam; falls back to plain AdamW at ~4x optimizer
  memory if unavailable)
- `tensorboard` (optional; for `--tb` logging — not bundled with torch, install
  separately; if absent, `--tb` warns and falls back to stdout)
- `flash-attn` (optional; for `--flash-attn` — build from source on ROCm with
  `pip install flash-attn --no-build-isolation`; falls back to standard attention)
- `torchao` (optional; for `--dtype fp8` — FP8 training on mi300x/MI325X; falls
  back to BF16 if absent)

`requirements.txt` lists tested-known-good versions for convenience, not as a
strict constraint — if your ROCm stack needs a different torch, override it.
the only hard pin is `transformers` (the gemma4config model_type registration
differs across versions).

## contributing

see [`CONTRIBUTING.md`](CONTRIBUTING.md) for the ground rules. short version:
no claims the code doesn't back up, no mocked self-tests, and model-family
constants go in CLI flags, not new hardcoded branches. if you add a tool,
give it a `--selftest` (or, if it's a transformation tool that needs a real
checkpoint to run, pytest coverage of its logic instead — see `tests/`
above for what that looks like in practice).

## design rationale

this toolkit started from a single-gpu constraint but was designed to scale
without changing tools. the same `train_cpt.py` handles one card (windowed
layer-freezing + gradient checkpointing) or a cluster (`--ddp`/`--fsdp` via
`torchrun`). scaling is a flag, not a rewrite.

**full-parameter training only** — no LoRA, no adapters. a low-rank
approximation isn't training the model; it's training a cheaper stand-in.
that tradeoff doesn't improve with more gpus.

**failure survival is a first-class concern.** checkpoint atomicity (two-phase
`os.replace`), auto-resume with no flags, and `catch_and_resume.sh`'s
supervisor loop exist because rented hardware fails. the `--ddp`/`--fsdp`
SIGTERM broadcast ensures all ranks checkpoint together on preemption.

**rocm-specific, not cuda-assumed.** the `rocm_env.py` gfx arch detector was
written after hitting a real, silent kfd `gfx_target_version` misdetection on
mi300x. the FP8 capability gate (`get_device_capability` check) prevents
`_scaled_mm` crashes on non-gfx94x cards. the flash-attn gate excludes
gfx8xx/gfx900 where ROCm wheels don't ship kernels.

**verified, not assumed.** every fix described in this README — the checkpoint
corruption window, the gqa-expansion crash, the DDP eval deadlock, the FSDP
tied-weight duplication — was found by reading the code path and reproducing
the failure, not by trusting comments. see [testing](#testing) for what
actually runs before anything here is considered done.

## license

apache license 2.0 — see [license](LICENSE).
