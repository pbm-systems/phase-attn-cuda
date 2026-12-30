# PhaseAttn Native `ggml-cuda` Port for `llama.cpp`

Native NVIDIA CUDA (`ggml-cuda`) implementation of [**PhaseAttn v3.0**](https://github.com/jacksonjp0311-gif/phase-attn) (`phase_q3`, `phase_q2`, `phase_e8`, Block-64 Partial-RoPE subspace decoupling, protected `qwen4exp` QSA sparse indexer `PHASEATTN_IDX_TYPE`, and optional Identity-A deferred Value carrier restore `PHASEATTN_V_MEAN_FILE`), rebased cleanly onto upstream **`ggml-org/llama.cpp` v1.2.0 (`7b923e60a`)**.

> **Why this repo exists:** Upstream `jacksonjp0311-gif/phase-attn` ships a `ggml-vulkan` + `ggml-cpu` patch against `llama.cpp` `1579b0254`. On NVIDIA GPUs (including multi-GPU Blackwell `sm_120` rigs), running Vulkan forfeits native `ggml-cuda` FlashAttention, CUDA Graphs, and established `--tensor-split` / `--mmproj` pipelines. This port implements **switch-free, branchless** analytical Lloyd-Max (`phase_q3`, `phase_q2`) and 240-root Conway-Sloane $E_8$ Gosset lattice (`phase_e8`) quantizers, FlashAttention decode/prefill paths, and `lightning-indexer` support directly in **`ggml-cuda`** with **zero Vulkan dependencies and zero register spills**.

---

## Verified Blackwell (`2× RTX 5060 Ti 16 GB`, `sm_120a`, CUDA 13.1.115) Receipts (v2 Branchless Kernels)

- **Patch base:** `ggml-org/llama.cpp` commit `7b923e60af99239b876f33c192b736623ab573cf` (`v1.2.0`, 85 files changed, `+1801 / -18`, 0 Vulkan files).
- **Patch SHA-256:** `5dc0a679c04979d98f63f99b501b23a41b45303d9ac52714a4f7ae6efc4b1590`
- **Upstream algorithm pin:** `jacksonjp0311-gif/phase-attn` commit `8ebb5d889f209819e020cd5fb1ddc75bcdc9578b` (MIT).
- **`ptxas` (`sm_120a`) telemetry:** **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** across all `flash_attn_ext_vec` `D=256` kernels (`phase_q3`: `239–255` regs vs `q8_0` `254–255`; `phase_q2` & `phase_q2/phase_e8`: **`125–208` regs** — ~50 fewer registers than `q8_0`).
- **Sealed JSON Receipt:** [`receipts/blackwell_2x5060ti_receipt.json`](receipts/blackwell_2x5060ti_receipt.json)

### 1. Real-Silicon CPU-vs-CUDA Kernel Parity & Micro-Benchmarks (`phaseattn_cuda_parity`)

Full log: [`receipts/blackwell_2x5060ti_cuda_parity.log`](receipts/blackwell_2x5060ti_cuda_parity.log)

| Kernel / Operation | Formats Verified | Parity Result | Blackwell `sm_120a` Latency (`D=256`) |
|---|---|---|---|
| `cpy` / `set_rows(i64,i32,bf16)` / `get_rows` | `phase_q3`, `phase_q2`, `phase_e8` | **`0 byte diffs`**, `max_iso_dq_err = 0` | `set_rows` (`8192` rows): `q8_0` `99.3 µs` · `phase_q3` `102.3 µs` · **`phase_q2` `36.8 µs`** · **`phase_e8` `34.6 µs`** |
| `flash_attn_ext` (`D=64/128/256`, `n_batch=1/2`) | All 6 combos (`q3/q3`, `q2/q2`, `e8/e8`, `q2/e8`, `q3/q2`, `q3/e8`) | **`max_abs = 0.000000`**, `rel_l2 = 0.000000` | `n_kv=2048, b=1`: `q8_0` `29.1 µs` · **`phase_q2` `32.6 µs`** · `phase_q3` `39.3 µs` · `phase_q2/e8` `46.4 µs` |
| `flash_attn_ext` (`D=256`, `n_batch=16`, causal `-inf`, `nc=1`) | All 6 combos | `max_abs <= 0.000065`, `rel_l2 <= 0.000395` | — |
| `flash_attn_ext_rows` (`D=256`, `top_k=2048`, `n_rows=8192`) | `phase_q3/q3`, `phase_q2/q2`, `phase_q2/e8`, `phase_e8/e8` | **`max_abs = 0.000000`**, `rel_l2 = 0.000000` | `q8_0` `31.1 µs` · **`phase_q2` `33.8 µs`** · `phase_q3` `42.3 µs` · `phase_q2/e8` `49.9 µs` |
| `lightning_indexer` (`qwen4exp` QSA sparse indexer) | `q4_0`, `q8_0`, `phase_q3`, `phase_q2`, `phase_e8` | `max_abs = 0.000000` (`b=1`), `<= 0.000978` (`b=4/16`) | — |

### 2. Live `Qwen4-35B-A3B` Dual-GPU `8K / 64K / 128K` Sweep (`2× RTX 5060 Ti 16 GB`, `294,912` ctx, `--tensor-split 0.88,1.12`, `--mmproj`)

Measured end-to-end against `llama-server` (`predicted_n = 256`, server-reported `timings.predicted_per_second` & `prompt_per_second`, `nvidia-smi` peak VRAM across both GPUs, `0` Xids):

| KV Cache Config (`-c 294912`, 1 slot) | Peak VRAM (`128K`) | VRAM Freed vs `q8_0` | Decode @ `8K` | Decode @ `64K` | Decode @ `128K` (`143K` tok) | Prefill @ `128K` |
|---|---:|---:|---:|---:|---:|---:|
| Stock `llama.cpp v1.2.0` (`q8_0 / q8_0`) | `28,514 MiB` (`27.85 GiB`) | Baseline | `85.03 tok/s` | `76.68 tok/s` | `70.54 tok/s` | `2,886.2 tok/s` |
| **PhaseAttn v2 CUDA (`phase_q3 / phase_q3`, `idx=q8_0` default)** | **`26,620 MiB` (`26.00 GiB`)** | **`+1,894 MiB` (`+1.85 GiB`)** | **`81.86 tok/s`** (`96.3%`) | **`75.44 tok/s`** (`98.4%`) | **`67.95 tok/s`** (`96.3%`) | **`2,888.3 tok/s`** (`100.1%`) |
| **PhaseAttn v2 CUDA (`phase_q2 / phase_e8`, `idx=q8_0` default)** | **`26,060 MiB` (`25.45 GiB`)** | **`+2,454 MiB` (`+2.40 GiB`)** | **`83.12 tok/s`** (`97.8%`) | **`74.84 tok/s`** (`97.6%`) | **`68.05 tok/s`** (`96.5%`) | **`2,889.4 tok/s`** (`100.1%`) |
| *v2 (`idx=q4_0` opt-in)* | *`26,260` / `25,700 MiB`* | *`+2.20` / `+2.75 GiB`* | *—* | *—* | *—* | *—* |

- **v1 → v2 branchless kernel speedup:** Removing 8-way/28-way `switch` tables, eliminating `if (idx < 112)` E8 warp divergence, hoisting block scale `d`, and switching to single-byte quad loads lifted **`phase_q2/phase_e8` decode by `+20.3%` to `+26.7%`** (`56.6 → 68.1 tok/s` @128K, `65.6 → 83.1 tok/s` @8K) and **`phase_q3` by `+9.0%` to `+11.1%`** (`62.3 → 68.0 tok/s` @128K) — bringing both within **1.6%–3.7% of stock `q8_0` decode** and **100.1% of `q8_0` prefill** on `448 GB/s` GDDR7 Blackwell!
- **End-to-end tool-use & reasoning parity (`phase_q3 / phase_q3`, `idx=q8_0`):** Verified **exact parity (`4/14` vs `4/14` stock `q8_0`)** on a blind 14-case deterministic agentic tool-use & reasoning holdout suite, with **`0` behavioral regressions** across golden and multi-turn trajectory checks (`0` GPU Xids).
- **Exact VRAM accounting:** On `qwen4exp` (30 GDN recurrent layers + 10 QSA full-attention layers, `indexer_kpool_row=2`), `PHASEATTN_IDX_TYPE` defaults to **`q8_0`** to protect QSA sparse-pool recall (`+1.85–2.40 GiB` freed per `294K` slot; set `PHASEATTN_IDX_TYPE=q4_0` for `+2.20–2.75 GiB` per `294K` slot, scaling to **`+7.8–10.5 GiB`** at `1M` context).

---

## Quick Start

```bash
# Build llama-server, llama-bench, llama-perplexity, test-backend-ops, and phaseattn_cuda_parity
CUDA_ARCH=120-real JOBS=8 ./scripts/build_cuda.sh
# (Use CUDA_ARCH=89-real for Ada, 86-real for Ampere, 90-real for Hopper, or CUDA_ARCH=native)

# 1. Verify bit-exact CPU-vs-CUDA kernel parity & micro-benchmarks on your GPU first
./build/llama.cpp/build-cuda/bin/phaseattn_cuda_parity

# 2. Run Qwen4-35B-A3B with native CUDA PhaseAttn KV cache (idx defaults to q8_0)
./build/llama.cpp/build-cuda/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B-Q4_K_M.gguf \
  -ngl 99 -c 294912 --flash-attn on \
  --cache-type-k phase_q3 --cache-type-v phase_q3

# Or asymmetric 9.48x main KV compression (Keys 2.25b, Values 1.125b E8 lattice):
./build/llama.cpp/build-cuda/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B-Q4_K_M.gguf \
  -ngl 99 -c 524288 --flash-attn on \
  --cache-type-k phase_q2 --cache-type-v phase_e8
```

---

## Repository Structure

```text
phase-attn-cuda/
├── patches/
│   └── phaseattn_llamacpp_cuda_7b923e60a.patch   # 85-file native ggml-cuda patch vs llama.cpp v1.2.0
├── tests/
│   └── phaseattn_cuda_parity.cu                  # Standalone CPU-vs-CUDA parity & latency bench suite
├── scripts/
│   └── build_cuda.sh                             # Reproducible CUDA build + parity binary compiler
├── benchmarks/
│   └── agentic_longctx_kv_probe.py               # 16-turn ~42K unconstrained agentic KV drift probe
├── receipts/
│   ├── blackwell_2x5060ti_cuda_parity.log        # Real 2x RTX 5060 Ti (sm_120a) parity + bench log
│   └── blackwell_2x5060ti_receipt.json           # SHA-256 sealed Blackwell benchmark & parity receipt
└── LICENSE                                       # MIT (preserving upstream PhaseAttn & ggml notices)
```

---

## Attribution & License

- Original PhaseAttn algorithm, Pre-RoPE Gauge Framing, $E_8$ lattice formulation, and reference `llama.cpp` Vulkan patch by **James Jackson** ([`jacksonjp0311-gif/phase-attn`](https://github.com/jacksonjp0311-gif/phase-attn), MIT).
- Base inference engine & `ggml-cuda` backend by **The ggml / `llama.cpp` authors** ([`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), MIT).
- Native `ggml-cuda` port, branchless FlashAttention & E8 kernels, `lightning-indexer` CUDA integration, parity/benchmark harness, and Blackwell (`sm_120a`) verification by **PBM Systems** (MIT).
