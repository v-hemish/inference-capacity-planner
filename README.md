# inference-capacity-planner

[![CI](https://github.com/v-hemish/inference-capacity-planner/actions/workflows/ci.yml/badge.svg)](https://github.com/v-hemish/inference-capacity-planner/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A lightweight, **CPU-only**, zero-dependency Python CLI and library for analytical LLM inference memory estimation, KV cache sizing (MHA, GQA, and MQA), tensor-parallel sharding analysis, and approximate GPU capacity planning.

No GPU, model weight downloads, external APIs, or cloud infrastructure are required.

---

## Why This Tool Exists

When sizing deployments for engines such as vLLM, SGLang, or TensorRT-LLM, back-of-the-envelope calculations frequently fail in three places:

1. **Conflating binary `GiB` (2³⁰ bytes) with decimal `GB` (10⁹ bytes)** — a 7.4% error that turns tight fits into OOMs.
2. **Assuming MHA instead of GQA/MQA** — overestimating KV cache by 4×–8× on modern models like Llama 3.1 and Qwen 2.5.
3. **Ignoring non-weight runtime overhead & TP KV head replication** — underestimating CUDA context, activation buffers, CUDA graphs, allocator fragmentation, quantization metadata, and replicated KV heads when `tp_size > num_key_value_heads`.

`inference-capacity-planner` keeps exact byte counts internally, displays both **GiB** and **GB** explicitly, surfaces every modeling assumption, and refuses to produce silently wrong numbers for unsupported architectures (such as DeepSeek MLA or Mamba/SSM).

---

## Installation

Requires Python 3.11+.

```bash
# Clone and install with uv (recommended)
git clone https://github.com/v-hemish/inference-capacity-planner.git
cd inference-capacity-planner
uv venv --python 3.12
uv pip install -e ".[dev]"

# Or with standard pip
pip install -e .
```

Installing exposes both `inference-capacity-planner` and the short alias `icp` (as well as `python -m inference_capacity_planner`).

---

## Quick Start

### 1. Estimate single-GPU capacity (consumer GPU: RTX 5070 Ti 16 GB)

```bash
icp estimate \
  --model llama-3.1-8b \
  --gpu rtx-5070-ti \
  --weight-precision awq \
  --seq-len 4096 \
  --batch-size 4
```

Example output:

```text
Inference Capacity Estimate [FITS]
====================================================================
Model          : llama-3.1-8b (8.03B params, GQA 32Q/8KV, head_dim=128)
Hardware       : 1x rtx-5070-ti (16.00 GiB (17.18 GB) VRAM/GPU, usable cap 90% = 14.40 GiB (15.46 GB))
Workload       : weights=awq (4 bpp), kv_cache=bf16, seq_len=4,096, batch=4
--------------------------------------------------------------------
Estimated Memory Breakdown (Per GPU):
  Weights                  : 4.11 GiB (4.42 GB)
  KV Cache                 : 2.00 GiB (2.15 GB)  [128.0 KiB/tok/GPU]
  Runtime Overhead         : 1.81 GiB (1.94 GB)
    - CUDA Context         : 0.75 GiB (0.81 GB)
    - Activation Workspace : 0.50 GiB (0.54 GB)
    - CUDA Graphs          : 0.25 GiB (0.27 GB)
    - Allocator Frag.      : 0.31 GiB (0.33 GB)
--------------------------------------------------------------------
  Total Required / GPU     : 7.92 GiB (8.50 GB) (49.5% of total VRAM)
  Usable Budget / GPU      : 14.40 GiB (15.46 GB)
  Headroom vs Usable Cap   : +6.48 GiB (+6.96 GB)
--------------------------------------------------------------------
Assumptions & Notes:
  * Includes 10.0% quantization metadata & unquantized-layer allowance (awq).
  * All figures are analytical estimates, not hardware-measured telemetry.
```

### 2. Estimate multi-GPU tensor parallelism (4x H100 80 GB, FP8 KV cache)

```bash
icp estimate \
  --model llama-3.1-70b \
  --gpu h100-80gb \
  --tp-size 4 \
  --weight-precision bf16 \
  --kv-cache-dtype fp8 \
  --seq-len 8192 \
  --batch-size 16
```

Example output:

```text
Inference Capacity Estimate [FITS]
====================================================================
Model          : llama-3.1-70b (70.60B params, GQA 64Q/8KV, head_dim=128)
Hardware       : 4x h100-80gb-sxm (80.00 GiB (85.90 GB) VRAM/GPU, usable cap 90% = 72.00 GiB (77.31 GB))
Workload       : weights=bf16 (16 bpp), kv_cache=fp8, seq_len=8,192, batch=16
--------------------------------------------------------------------
Estimated Memory Breakdown (Per GPU):
  Weights                  : 34.85 GiB (37.42 GB)
  KV Cache                 : 5.00 GiB (5.37 GB)  [40.0 KiB/tok/GPU]
  Runtime Overhead         : 3.49 GiB (3.75 GB)
    - CUDA Context         : 0.75 GiB (0.81 GB)
    - Activation Workspace : 0.50 GiB (0.54 GB)
    - CUDA Graphs          : 0.25 GiB (0.27 GB)
    - Allocator Frag.      : 1.99 GiB (2.14 GB)
  NCCL Workspace (TP=4)    : 0.25 GiB (0.27 GB)
--------------------------------------------------------------------
  Total Required / GPU     : 43.59 GiB (46.81 GB) (54.5% of total VRAM)
  Usable Budget / GPU      : 72.00 GiB (77.31 GB)
  Headroom vs Usable Cap   : +28.41 GiB (+30.50 GB)
  Cluster KV Cache Total   : 20.00 GiB (21.47 GB) (KV heads/GPU=2, replication=1x)
```

### 3. Compare across consumer and datacenter GPUs

```bash
icp compare \
  --model llama-3.1-8b \
  --gpus rtx-5070-ti,rtx-4090,a100-80gb-sxm,h100-80gb-sxm \
  --precisions bf16,fp8,awq \
  --seq-len 4096
```

Example output:

```text
Scenario Comparison: llama-3.1-8b (TP=1, kv=bf16, seq_len=4,096, batch=1)
====================================================================================
GPU              Weights  W/GPU GiB KV/GPU GiB Req/GPU GiB Usable GiB  Fits  MaxConc
------------------------------------------------------------------------------------
rtx-5070-ti      bf16         14.96       0.50       17.73      14.40    NO        0
rtx-5070-ti      fp8           7.63       0.50       10.03      14.40   YES        9
rtx-5070-ti      awq           4.11       0.50        6.34      14.40   YES       16
rtx-4090         bf16         14.96       0.50       17.73      21.60   YES        8
rtx-4090         fp8           7.63       0.50       10.03      21.60   YES       23
rtx-4090         awq           4.11       0.50        6.34      21.60   YES       30
a100-80gb-sxm    bf16         14.96       0.50       17.73      72.00   YES      104
a100-80gb-sxm    fp8           7.63       0.50       10.03      72.00   YES      119
a100-80gb-sxm    awq           4.11       0.50        6.34      72.00   YES      126
h100-80gb-sxm    bf16         14.96       0.50       17.73      72.00   YES      104
h100-80gb-sxm    fp8           7.63       0.50       10.03      72.00   YES      119
h100-80gb-sxm    awq           4.11       0.50        6.34      72.00   YES      126
------------------------------------------------------------------------------------
Note: All figures are analytical estimates in binary GiB, not measured telemetry.
```

### 4. Other Commands

```bash
# Solve for maximum concurrent sequences at 8K context on RTX 4090
icp max-concurrency --model qwen2.5-7b --gpu rtx-4090 --weight-precision fp8 --seq-len 8192

# Solve for maximum context length at batch size 4 on A100 80 GB
icp max-context --model qwen2.5-32b --gpu a100-80gb --weight-precision bf16 --batch-size 4

# Load an arbitrary local Hugging Face config.json (offline, zero downloads)
icp estimate --model-config /path/to/config.json --gpu rtx-4090 --format json

# Specify custom GPU VRAM in decimal GB vs binary GiB
icp estimate --model llama-3.1-8b --vram-gb 24 --weight-precision awq --format json

# Inspect built-in verified catalogs
icp list-models
icp list-gpus

# Run reproducible consumer + datacenter example script
python examples/gpu_capacity_scenarios.py
```

---

## Built-In Catalogs

### Models (verified against public Hugging Face `config.json`)

| Model | Params | Layers | Q / KV Heads | Head Dim | Attention | Max Context | BF16 KV / Token |
| :--- | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| `llama-3.1-8b` | 8.03B | 32 | 32 / 8 | 128 | GQA | 131,072 | 128 KiB |
| `llama-3.1-70b` | 70.60B | 80 | 64 / 8 | 128 | GQA | 131,072 | 320 KiB |
| `qwen2.5-7b` | 7.61B | 28 | 28 / 4 | 128 | GQA | 131,072 | 56 KiB |
| `qwen2.5-32b` | 32.50B | 64 | 40 / 8 | 128 | GQA | 131,072 | 256 KiB |
| `qwen2.5-72b` | 72.70B | 80 | 64 / 8 | 128 | GQA | 131,072 | 320 KiB |
| `mistral-7b-v0.3` | 7.25B | 32 | 32 / 8 | 128 | GQA | 32,768 | 128 KiB |
| `falcon-7b` | 6.92B | 32 | 71 / 1 | 64 | MQA | 2,048 | 8 KiB |

### GPUs (verified against NVIDIA specifications)

| GPU | VRAM (GiB / GB) | Memory Type | Bandwidth |
| :--- | :---: | :---: | ---: |
| `rtx-5070-ti` | 16.00 GiB / 17.18 GB | GDDR7 | 896 GB/s |
| `rtx-4090` | 24.00 GiB / 25.77 GB | GDDR6X | 1,008 GB/s |
| `a100-80gb-pcie` | 80.00 GiB / 85.90 GB | HBM2e | 1,935 GB/s |
| `a100-80gb-sxm` | 80.00 GiB / 85.90 GB | HBM2e | 2,039 GB/s |
| `h100-80gb-pcie` | 80.00 GiB / 85.90 GB | HBM3 | 2,000 GB/s |
| `h100-80gb-sxm` | 80.00 GiB / 85.90 GB | HBM3 | 3,350 GB/s |

*(GPU DRAM/HBM chips are physically addressed in binary GiB; use `--vram-gb` when modeling a strict decimal GB budget.)*

---

## Mathematical Formulation

### 1. Model Weight Memory

$$\text{Weights}_{\text{raw}} = \left\lceil N_{\text{params}} \cdot \frac{b_{\text{eff}}}{8} \right\rceil$$

$$\text{Weights}_{\text{total}} = \text{Weights}_{\text{raw}} + \left\lceil \text{Weights}_{\text{raw}} \cdot r_{\text{meta}} \right\rceil$$

Where $b_{\text{eff}}$ is effective bits per parameter (e.g. `16` for BF16/FP16, `8` for FP8/INT8, `4` for AWQ/GPTQ/NF4) and $r_{\text{meta}}$ accounts for group-wise quantization scales, zero-points, and unquantized layers (embeddings, RMSNorm/LayerNorm, `lm_head`). Pass `--no-quant-metadata` to inspect raw payload bytes only.

### 2. KV Cache Memory (MHA / GQA / MQA)

$$\text{KV}_{\text{per\_token}} = 2 \cdot L \cdot H_{\text{kv}} \cdot d_{\text{head}} \cdot B_{\text{kv}}$$

$$\text{KV}_{\text{total}} = \left\lceil \text{KV}_{\text{per\_token}} \cdot S_{\text{eff}} \cdot B \right\rceil$$

- Factor **2**: stores both Key ($K$) and Value ($V$) tensors.
- $L$: `num_hidden_layers`.
- $H_{\text{kv}}$: `num_key_value_heads` (1 for MQA, $< H_q$ for GQA, $= H_q$ for MHA).
- $d_{\text{head}}$: explicit `head_dim` if defined, else `hidden_size // num_attention_heads`.
- $B_{\text{kv}}$: bytes per KV element (`2.0` BF16/FP16, `1.0` FP8/INT8, `0.5` INT4).
- $S_{\text{eff}}$: effective sequence length (optionally capped by `sliding_window` and/or rounded up to a multiple of `--kv-block-size`).
- $B$: concurrent batch size.

### 3. Tensor Parallelism & KV Head Replication

For tensor-parallel degree $TP$:

- **Weights per GPU**: $W_{\text{gpu}} = \left\lceil W_{\text{total}} \cdot r_{\text{rep}} + W_{\text{total}} \cdot (1 - r_{\text{rep}}) / TP \right\rceil$ (default $r_{\text{rep}} = 2\%$ for replicated norms/buffers), plus per-rank NCCL workspace when $TP > 1$.
- **KV heads per GPU**:
  - If $TP \le H_{\text{kv}}$ (and $TP \mid H_{\text{kv}}$): each rank stores $H_{\text{kv}} / TP$ KV heads (replication factor $= 1$).
  - If $TP > H_{\text{kv}}$ (and $H_{\text{kv}} \mid TP \mid H_q$): each rank stores $1$ KV head and each KV head is replicated across $TP / H_{\text{kv}}$ ranks, increasing aggregate cluster KV memory by $TP / H_{\text{kv}}\times$.

---

## Assumptions and Limitations

All numbers emitted by this tool are **analytical estimates**, not hardware-measured telemetry or throughput guarantees. Always validate final serving footprints on target GPUs.

- **CUDA Context Overhead (`--cuda-context-gib`, default `0.75 GiB`)**: Approximates CUDA driver/runtime + cuBLAS/cuDNN handles; real values vary by CUDA version and PyTorch build.
- **Activation Memory (`--activation-workspace-gib`, default `0.50 GiB`)**: Fixed scratchpad allowance; very large prefill chunk sizes (e.g., 32K–128K single-chunk prefill without chunked prefill) can temporarily spike activation memory well above 0.5 GiB.
- **CUDA Graphs (`--cuda-graphs-gib`, default `0.25 GiB`)**: Approximates captured decode graph memory across batch buckets; set to `0` for eager execution or higher when capturing many batch sizes.
- **Allocator Fragmentation (`--fragmentation-ratio`, default `5%`)**: Models PyTorch/CUDA caching allocator slack and usable VRAM cap (`--gpu-memory-utilization`, default `0.90`, similar to vLLM).
- **Quantization Metadata**: Preset overhead ratios (`fp8`: 2%, `int8`: 3%, `int4/awq/gptq`: 10%, `nf4`: 12%) approximate group scales, zero-points, and FP16 embeddings/norms/`lm_head`. Actual checkpoint sizes vary by quantization recipe and group size.
- **PagedAttention (`--kv-block-size`)**: Optional block rounding models worst-case last-block internal padding per sequence; it does not model dynamic prefix caching / shared system-prompt reuse.
- **Sliding-Window Attention (`--apply-sliding-window`)**: Dense full-context KV cache is estimated by default unless `--apply-sliding-window` is passed.
- **Tensor Parallelism**: Assumes homogeneous GPUs and models memory footprint only — does not estimate NVLink/PCIe all-reduce latency, network topology, or tokens/sec throughput.
- **Unsupported Attention / State Architectures**: `load_model_spec_from_hf_config` explicitly raises `UnsupportedArchitectureError` for Multi-head Latent Attention (MLA, e.g. DeepSeek-V2/V3 with `kv_lora_rank`), recurrent/SSM models (`mamba`, `mamba2`, `jamba`, `rwkv`), and Mixture-of-Experts configs lacking an explicit `--params-b` total parameter count.

---

## Testing & Development

```bash
# Format & lint checks
uv run ruff format --check .
uv run ruff check .

# Run full unit, CLI, and invariant test suite (65 tests)
uv run pytest -v
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for pull request workflow and guidelines.
