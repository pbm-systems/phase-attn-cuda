# PhaseAttn Native `ggml-cuda` Port for `llama.cpp`

Native NVIDIA CUDA (`ggml-cuda`) implementation of [**PhaseAttn v3.0**](https://github.com/jacksonjp0311-gif/phase-attn) (`phase_q3`, `phase_q2`, `phase_e8`, Block-64 Partial-RoPE subspace decoupling, protected `qwen4exp` QSA sparse indexer `PHASEATTN_IDX_TYPE`, and optional Identity-A deferred Value carrier restore `PHASEATTN_V_MEAN_FILE`), rebased cleanly onto upstream **`ggml-org/llama.cpp` v1.2.0 (`7b923e60a`)**.

> **Why this repo exists:** Upstream `jacksonjp0311-gif/phase-attn` ships a `ggml-vulkan` + `ggml-cpu` patch against `llama.cpp` `1579b0254`. On NVIDIA GPUs (including multi-GPU Blackwell `sm_120` rigs), running Vulkan forfeits native `ggml-cuda` FlashAttention, CUDA Graphs, and established `--tensor-split` / `--mmproj` pipelines. This port implements the exact zero-LUT analytical Lloyd-Max (`phase_q3`, `phase_q2`) and 240-root Conway-Sloane $E_8$ Gosset lattice (`phase_e8`) quantizers, FlashAttention decode/prefill paths, and `lightning-indexer` support directly in **`ggml-cuda`** with **zero Vulkan dependencies**.

---

## Verified Blackwell (`2× RTX 5060 Ti 16 GB`, `sm_120a`, CUDA 13.1.115) Receipts

- **Patch base:** `ggml-org/llama.cpp` commit `7b923e60af99239b876f33c192b736623ab573cf` (`v1.2.0`, 85 files changed, `+1648 / -18`, 0 Vulkan files).
- **Patch SHA-256:** `fab8c3f20bb65c104606a1752a1d34a8830e9be19fb579bd11dc9e902f8e4d61`
- **Upstream algorithm pin:** `jacksonjp0311-gif/phase-attn` commit `8ebb5d889f209819e020cd5fb1ddc75bcdc9578b` (MIT).
- **Sealed JSON Receipt:** [`receipts/blackwell_2x5060ti_receipt.json`](receipts/blackwell_2x5060ti_receipt.json)

### 1. Real-Silicon CPU-vs-CUDA Kernel Parity (`phaseattn_cuda_parity`)

Full log: [`receipts/blackwell_2x5060ti_cuda_parity.log`](receipts/blackwell_2x5060ti_cuda_parity.log)

| Kernel / Operation | Formats Verified | Result |
|---|---|---|
| `cpy` / `set_rows(i64,i32,bf16)` / `get_rows` | `phase_q3`, `phase_q2`, `phase_e8` | **`0 byte diffs`**, `max_iso_dq_err = 0` |
| `flash_attn_ext` (`D=64/128/256`, `n_batch=1/2`) | All 6 combos (`q3/q3`, `q2/q2`, `e8/e8`, `q2/e8`, `q3/q2`, `q3/e8`) | **`max_abs = 0.000000`**, `rel_l2 = 0.000000` |
| `flash_attn_ext` (`D=256`, `n_batch=16`, causal `-inf`, non-contiguous `nc=1`) | All 6 combos | `max_abs <= 0.000065`, `rel_l2 <= 0.000395` |
| `flash_attn_ext_rows` (`D=256`, `ne3=2`, `pad=-1`) | `phase_q3/q3`, `phase_q2/e8` | **`max_abs = 0.000000`**, `rel_l2 = 0.000000` |
| `lightning_indexer` (`qwen4exp` QSA sparse indexer, `h=4/16`, `b=1/4/16`) | `q4_0`, `q8_0`, `phase_q3`, `phase_q2`, `phase_e8` | `max_abs = 0.000000` (`b=1`), `<= 0.000978` (`b=4/16`) |

### 2. Live `Qwen4-35B-A3B` Dual-GPU `8K / 64K / 128K` Sweep (`2× RTX 5060 Ti 16 GB`, `294,912` ctx, `--tensor-split 0.88,1.12`, `--mmproj`)

Measured end-to-end against `llama-server` (`predicted_n = 256`, server-reported `timings.predicted_per_second` & `prompt_per_second`, `nvidia-smi` peak VRAM across both GPUs, `0` Xids):

| KV Cache Config (`-c 294912`, 1 slot) | Peak VRAM (`128K`) | VRAM Freed vs `q8_0` | Decode @ `8K` | Decode @ `64K` | Decode @ `128K` (`143K` tok) | Prefill @ `128K` |
|---|---:|---:|---:|---:|---:|---:|
| Stock `llama.cpp v1.2.0` (`q8_0 / q8_0`) | `28,514 MiB` (`27.85 GiB`) | Baseline | `85.03 tok/s` | `76.68 tok/s` | `70.54 tok/s` | `2,886.2 tok/s` |
| **PhaseAttn CUDA (`phase_q3 / phase_q3`, `idx=q4_0`)** | **`26,260 MiB` (`25.64 GiB`)** | **`+2,254 MiB` (`+2.20 GiB`)** | **`73.70 tok/s`** | **`67.88 tok/s`** | **`62.33 tok/s`** (`0.88×`) | **`2,887.1 tok/s`** (`1.00×`) |
| **PhaseAttn CUDA (`phase_q2 / phase_e8`, `idx=q4_0`)** | **`25,700 MiB` (`25.10 GiB`)** | **`+2,814 MiB` (`+2.75 GiB`)** | **`65.60 tok/s`** | **`61.07 tok/s`** | **`56.58 tok/s`** (`0.80×`) | **`2,871.1 tok/s`** (`0.99×`) |

- **Exact VRAM accounting:** On `qwen4exp` (30 GDN recurrent layers + 10 QSA full-attention layers, `indexer_kpool_row=2`), measured savings match analytical predictions within **4 MiB** (`+2.20 GiB` for `phase_q3 + idx=q4_0`, `+2.75 GiB` for `phase_q2/phase_e8 + idx=q4_0` per `294K` slot; scaling to **`+4.39–5.50 GiB`** at 2 slots and **`+7.8–10.5 GiB`** at `1M` context).
- **Zero prefill penalty:** `128K` prompt ingestion stays at **`2,871–2,887 tok/s`** (`99.5%–100.0%` of `q8_0`).
- **Honest decode-speed note (tuning headroom):** On `sm_120`, this first-pass `ggml-cuda` port performs scalar/warp analytical dequantization inside FlashAttention without custom PTX/tensor-core packing, trading `12%–20%` decode throughput vs `q8_0` (`62.3` / `56.6` vs `70.5 tok/s` at `128K`) in exchange for `2.20–2.75 GiB` of VRAM headroom and zero behavior regressions. PRs optimizing the inner `fattn-vec` / `fattn-tile` dequantizers are very welcome!
- **QSA indexer tradeoff:** Setting `PHASEATTN_IDX_TYPE=q8_0` instead of `q4_0` uses `+0.35 GiB` more at `294K` ctx while preserving maximum QSA top-64 sparse-pool recall.

---

## Quick Start

```bash
# Build llama-server, llama-bench, llama-perplexity, test-backend-ops, and phaseattn_cuda_parity
CUDA_ARCH=120-real JOBS=8 ./scripts/build_cuda.sh
# (Use CUDA_ARCH=89-real for Ada, 86-real for Ampere, 90-real for Hopper, or CUDA_ARCH=native)

# 1. Verify bit-exact CPU-vs-CUDA kernel parity on your GPU first
./build/llama.cpp/build-cuda/bin/phaseattn_cuda_parity

# 2. Run Qwen4-35B-A3B with native CUDA PhaseAttn KV cache + protected QSA indexer
PHASEATTN_IDX_TYPE=q4_0 ./build/llama.cpp/build-cuda/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B-Q4_K_M.gguf \
  -ngl 99 -c 294912 --flash-attn on \
  --cache-type-k phase_q3 --cache-type-v phase_q3

# Or asymmetric 9.48x main KV compression (Keys 2.25b, Values 1.125b E8 lattice):
PHASEATTN_IDX_TYPE=q4_0 ./build/llama.cpp/build-cuda/bin/llama-server \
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
│   └── phaseattn_cuda_parity.cu                  # Standalone CPU-vs-CUDA parity suite (cpy/FA/indexer)
├── scripts/
│   └── build_cuda.sh                             # Reproducible CUDA build + parity binary compiler
├── benchmarks/
│   └── agentic_longctx_kv_probe.py               # 16-turn ~42K unconstrained agentic KV drift probe
├── receipts/
│   ├── blackwell_2x5060ti_cuda_parity.log        # Real 2x RTX 5060 Ti (sm_120a) parity log
│   └── blackwell_2x5060ti_receipt.json           # SHA-256 sealed Blackwell benchmark & parity receipt
└── LICENSE                                       # MIT (preserving upstream PhaseAttn & ggml notices)
```

---

## Attribution & License

- Original PhaseAttn algorithm, Pre-RoPE Gauge Framing, $E_8$ lattice formulation, and reference `llama.cpp` Vulkan patch by **James Jackson** ([`jacksonjp0311-gif/phase-attn`](https://github.com/jacksonjp0311-gif/phase-attn), MIT).
- Base inference engine & `ggml-cuda` backend by **The ggml / `llama.cpp` authors** ([`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), MIT).
- Native `ggml-cuda` port, FlashAttention template wiring, `lightning-indexer` CUDA integration, parity harness, and Blackwell (`sm_120a`) verification by **PBM Systems** (MIT).
