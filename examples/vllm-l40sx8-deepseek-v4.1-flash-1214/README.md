# vLLM / L40S ×8 / DeepSeek V4.1 Flash 1214

Serves DeepSeek-V4.1-Flash-1214 across eight L40S GPUs with vLLM, using 8-way
tensor parallelism with expert parallelism over the MoE layers, DSA sparse
attention, Engram tables offloaded to host RAM, and dspark speculative
decoding with adaptive verification.

vLLM is not installed from PyPI here. Ada (sm_89) support for this model comes
from the [`yhfgyyf/vllm-deepseek-v4-sm89`](https://github.com/yhfgyyf/vllm-deepseek-v4-sm89)
fork, which publishes prebuilt CUDA-13.0 wheels on its release page.

## Target environment

| Item | Value |
| --- | --- |
| GPU | NVIDIA L40S ×8 (Ada / sm_89), 46068 MiB each |
| CUDA | toolkit 13.0 for runtime JIT (`/usr/local/cuda-13.0`); the wheel's native extensions are built with 13.2 |
| Python | 3.12.16 (the wheel is cp312-only) |
| Engine | `yhfgyyf/vllm-deepseek-v4-sm89` release `v0.33.0-vision14-sm89-sm120-cu130` |
| FlashInfer | `0.7.3+glm53.dsv41.vision4.sm89sm120.cu130.pt214.post1` (bundled, TP8-capable) |
| Torch / Triton / transformers | `2.14.0+cu130` / `3.8.0` / `5.22.2` |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (revision `1589ebaad349c28fa53ee02584ff0b48c1728522`) |
| Host memory | ≥ 256 GiB available for the 189 GiB Engram tables |
| Listen address | `0.0.0.0:8000` (API key required) |

The instance name is the model name: `deepseek-v4.1-flash-1214`.

## Prerequisites

The host must already be provisioned — service account, shared directories, and
the template unit. See [Provisioning the host](../../README.md#provisioning-the-host), or follow [`docs/SETUP.md`](../../docs/SETUP.md) for the whole procedure in order.

Pick an instance name — `deepseek-v4.1-flash-1214` throughout this document —
and create its directory:

```sh
sudo install -d -m 0755 -o root -g root /opt/llm-serv/deepseek-v4.1-flash-1214
```

`run` derives the virtualenv and env file paths from its own install location,
so any instance name works without editing the script.

### Build tooling

`uv` comes from [Provisioning the host](../../README.md#tooling). The rest is
specific to this build, installed once per host as your normal user:

```sh
# the interpreter this build uses; the runtime venv gets its own copy later
uv python install 3.12.16

# gh, used to pull the fork's prebuilt wheels
curl -OL https://github.com/cli/cli/releases/download/v2.97.0/gh_2.97.0_linux_amd64.tar.gz
tar zxvf gh_2.97.0_linux_amd64.tar.gz
mv gh_2.97.0_linux_amd64/bin/gh ~/.local/bin/
rm -rf gh_2.97.0_linux_amd64 gh_2.97.0_linux_amd64.tar.gz
```

### Runtime virtualenv

The virtualenv is created at its final path — a venv bakes absolute paths into
its scripts, so it cannot be built elsewhere and moved. Its interpreter has to
sit somewhere `llm-serv` can reach, so install that under `/opt/llm-serv` as well:

```sh
sudo env "PATH=$PATH" UV_PYTHON_INSTALL_DIR=/opt/llm-serv/python \
  uv python install 3.12.16
sudo env "PATH=$PATH" UV_PYTHON_INSTALL_DIR=/opt/llm-serv/python \
  uv venv --python 3.12.16 --seed /opt/llm-serv/deepseek-v4.1-flash-1214/.venv

gh release download v0.33.0-vision14-sm89-sm120-cu130 \
  --repo yhfgyyf/vllm-deepseek-v4-sm89 \
  --pattern 'flashinfer_python-0.7.3+glm53.dsv41.vision4.sm89sm120.cu130.pt214.post1-*.whl' \
  --pattern 'vllm-0.33.0+glm53.dsv41.vision14.sm89sm120.cu130-*.whl' \
  --pattern SHA256SUMS \
  --dir /tmp/vllm-sm89-sm120-vision14-release

(cd /tmp/vllm-sm89-sm120-vision14-release && sha256sum -c SHA256SUMS)

sudo env "PATH=$PATH" VIRTUAL_ENV=/opt/llm-serv/deepseek-v4.1-flash-1214/.venv \
  uv pip install --torch-backend=cu130 \
  /tmp/vllm-sm89-sm120-vision14-release/vllm-*glm53.dsv41.vision14.sm89sm120.cu130-*.whl \
  /tmp/vllm-sm89-sm120-vision14-release/flashinfer_python-*vision4.sm89sm120.cu130.pt214.post1-*.whl \
  'transformers==5.22.2' 'triton==3.8.0'

rm -rf /tmp/vllm-sm89-sm120-vision14-release
```

Use the `vision14` vLLM wheel and the bundled FlashInfer `vision4 post1` from
this release. No post-install patch is needed.

The fork's published `vision14` wheels do **not** include the A/B/D tuning
controls (`VLLM_DSV41_INDEXER_TP4`, `FLASHINFER_DSV41_PAIRED_SWA`,
`VLLM_DSV41_INLINE_WOB_QUANT`); leave them unset.

### Scripts

```sh
sudo install -o root -g llm-serv -m 0750 run         /opt/llm-serv/deepseek-v4.1-flash-1214/run
sudo install -o root -g llm-serv -m 0640 env.example /etc/llm-serv/deepseek-v4.1-flash-1214.env
sudoedit /etc/llm-serv/deepseek-v4.1-flash-1214.env   # replace the placeholder with the real key
```

### Model files

```sh
sudo env "PATH=$PATH" uvx hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --local-dir /opt/llm-serv/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/
```

The checkpoint is 510 GB (475 GiB) on disk across 48 safetensors shards.

### Start

```sh
sudo systemctl enable --now llm-serv@deepseek-v4.1-flash-1214
```

Loading a model of this size across eight GPUs takes several minutes; follow it
with `sudo tail -f /var/log/llm-serv/deepseek-v4.1-flash-1214-stderr.log`.

## Measured result

With the defaults in `run` on eight L40S GPUs:

| Item | Value |
| --- | --- |
| KV cache | 1,934,111 tokens (2.42 GiB/worker) |
| Maximum concurrency at 512k | 3.69x |
| Weights + non-torch | 38.41 GiB/GPU |
| Peak activation | 1.83 GiB/GPU |
| CUDAGraph memory | 0.48 GiB/GPU |
| Encoder budget | 4,096 tokens (4 full-size images per step) |

Verified endpoints: text completion, reasoning (`reasoning` field), tool calls
and image input.

## Benchmark

`vllm bench serve` (random dataset, 128 output tokens, `temperature=0`,
`ignore_eos`, seed 0; 8/16 requests at 2K C1/C4, 4/8 at 8K). Output throughput
is end-to-end and includes prefill; decode speed is `1000 / TPOT`.

| Concurrency | Input | TTFT mean (ms) | TPOT mean (ms) | Decode tok/s | Output tok/s | Total tok/s | DSpark acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 2,048 | 500 | 6.38 | 157 | 97.7 | 1,660 | 39.5 % |
| C4 | 2,048 | 957 | 25.05 | 40 | 119.2 | 2,027 | 25.0 % |
| C1 | 8,192 | 2,574 | 4.87 | 205 | 40.1 | 2,606 | 56.0 % |
| C4 | 8,192 | 1,870 | 41.20 | 24 | 67.7 | 4,398 | 39.8 % |

The random-token dataset is the worst case for DSpark acceptance. On real
prompts (256 output tokens, `temperature=0`, thinking off):

| Task | Acceptance | Accepted length |
| --- | ---: | ---: |
| Copy a ~1k-token passage | 91.4 % | 7.40 |
| Generate a Python function | 57.7 % | 5.04 |
| Explain TCP congestion control | 21.2 % | 2.48 |

The counters count proposed drafts before adaptive verification trims the
verification budget, so the open-ended prose figure understates the effective
gain; accepted length (`1 + accepted/drafts`) is the useful number (2.5x–7.4x
fewer decode rounds than without speculation).

## Configuration rationale

### Parallelism and memory

| Flag | Value | Rationale |
| --- | --- | --- |
| `--tensor-parallel-size <n>` | 8 | One rank per L40S; the model does not fit on fewer. `n` defaults to the number of visible devices; set `LLM_TENSOR_PARALLEL_SIZE` to force it |
| `--pipeline-parallel-size 1` | 1 | Single node |
| `--distributed-executor-backend mp` | mp | Engine workers as local processes |
| `--enable-expert-parallel` | on | Shards the routed experts across all eight ranks. Combined with TP8 this puts the ~286 GiB of non-Engram weights at ~35.8 GiB per GPU, which is what makes the rest of the budget fit |
| `--gpu-memory-utilization <f>` | 0.960 | Measured at 0.960 (42.66 GiB ceiling): 38.41 GiB weights + non-torch, 1.83 GiB peak activation, 0.48 GiB CUDA graphs, 2.42 GiB KV cache (1,934,111 tokens). Set `LLM_GPU_MEMORY_UTILIZATION` to override |
| `--max-model-len <n>` | 512k | Context length per sequence, matching the previous deployment. Set `LLM_MAX_MODEL_LEN` to override |
| `--max-num-seqs <n>` | 16 | Scheduling ceiling (max concurrent RUNNING sequences). Requests above it stay in the scheduler waiting queue — there is no error. The KV cache holds 1,934,111 tokens (3.69x at 512k; ~59 at 32k). The CUDA-graph capture size is derived from this value (`max(48, n × (1 + num_speculative_tokens))`), so 16 sequences stay fully graphed. Set `LLM_MAX_NUM_SEQS` to override |
| `--max-num-batched-tokens 4096` | 4096 | Per-step scheduling budget and multimodal encoder token budget (4 full-size images of 1024 tokens; per prompt 2). The profiled activation peak follows it, so lowering it moves memory to the KV cache. Must fit the spec-decode slot overhead (16 sequences × 8 slots = 128) |
| `--kv-cache-dtype fp8` | FP8 | Under V4.1 native attention this resolves to `fp8_ds_mla` (DeepSeek V4.1's native mixed FP8/FP4 cache, 288-byte global rows and 528-byte SWA rows). bf16 KV is rejected by this backend; `fp8` is the only accepted spelling |
| `--block-size 128` | 128 | Required for the V4.1 compressed-cache layout |
| `--prefill-schedule-interval 1` | 1 | Admit prefill every step |

### DeepSeek V4.1 specifics

| Flag / env | Rationale |
| --- | --- |
| `--trust-remote-code` | The model ships custom modelling code that vLLM must import |
| `--tokenizer-mode deepseek_v41` | Uses the V4.1 prompt encoder (interleaved images, tool calls, thinking mode, numeric reasoning effort) |
| `--attention-backend` (omitted) | Do **not** carry over the V4 `FLASHINFER_MLA_SPARSE_DSV4` name. V4.1 auto-selects its native SM89 backend (`FLASHINFER_MLA_SPARSE_DSV41` / native path) |
| `--engram-config '{"cpu_offload":true}'` | The two Engram tables are 189 GiB; `cpu_offload` keeps them in pinned host memory and out of VRAM. `disk_offload` is not available for this model |
| `--no-enable-extensible-kv-cache` | Keep conventional automatic KV sizing |
| `--enable-prefix-caching` | Reuses KV across chat turns that share a prefix |
| `--load-format safetensors --safetensors-load-strategy prefetch --safetensors-prefetch-num-threads 2` | Prefetch the 48-shard checkpoint into page cache while loading |
| `--limit-mm-per-prompt '{"image":2}'` | V4.1 accepts images (up to 2 per prompt); it supports no non-image modalities |
| `--speculative-config '{"method":"dspark",...}'` | dspark speculative decoding, 7 draft tokens (the fork's validated depth), block rejection, adaptive verification, draft tensor parallel = target TP (`draft_tensor_parallel_size`) |
| `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","max_cudagraph_capture_size":<n>}'` | Adaptive verification needs `FULL_AND_PIECEWISE`. Capture is in tokens: `run` derives it as `max(48, max_num_seqs × (1 + num_speculative_tokens))` = 128 at the defaults |
| `--reasoning-parser deepseek_v41` / `--tool-call-parser deepseek_v41` | V4.1 reasoning and tool-call formats (not `deepseek_v4`) |
| `--served-model-name deepseek-v4.1-flash-1214` | Model name exposed by the API, matching the instance name |
| `--default-chat-template-kwargs` via `LLM_REASONING_EFFORT` / `LLM_ENABLE_THINKING` | Defaults for requests that do not set their own. V4.1 accepts `reasoning_effort` as `none` (thinking off), `low`, `high`, `xhigh`, `max`, or an integer 1–100; `enable_thinking=false` turns thinking off. Default is `high` |

### Environment

| Variable | Rationale |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` | Tensor-parallel GPUs. Defaults to all eight; the degree is derived from the count unless `LLM_TENSOR_PARALLEL_SIZE` is set |
| `LLM_TENSOR_PARALLEL_SIZE` | Forces the tensor-parallel degree instead of deriving it from the device count |
| `LLM_MAX_MODEL_LEN` / `LLM_MAX_NUM_SEQS` | Context length and concurrent sequences, defaulting to 512k / 16 |
| `LLM_CUDAGRAPH_CAPTURE_SIZE` | Decode graph capture budget; defaults to `max(48, max_num_seqs × (1 + num_speculative_tokens))` = 128 at the defaults |
| `LLM_MAX_NUM_BATCHED_TOKENS` | Per-step scheduling budget, defaulting to 4096 (also the multimodal encoder token budget: 4 full-size images) |
| `LLM_NUM_SPECULATIVE_TOKENS` | DSpark draft depth, defaulting to 7 |
| `LLM_GPU_MEMORY_UTILIZATION` | GPU memory ceiling, defaulting to 0.960; drop to 0.94 / 0.93 if weight load OOMs |
| `FLASHINFER_CUDA_ARCH_LIST` / `TORCH_CUDA_ARCH_LIST` | 8.9 (Ada only) for JIT kernel compilation |
| `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` | Off (0) by default: enabling it stalls startup in the FlashInfer PCIe IPC all-reduce autotune |
| `TILELANG_CACHE_DIR` / `TRITON_CACHE_DIR` / `FLASHINFER_WORKSPACE_BASE` | JIT kernel caches, pinned under the per-instance `$HOME` (`/var/lib/llm-serv/<instance>/.cache/`) so Triton, TileLang and FlashInfer kernels compiled on one start are reused on the next instead of recompiled |
| `NCCL_SHM_DISABLE=1` | Shared-memory transport is unusable between the ranks here; NCCL falls back to peer-to-peer |
| `FLASHINFER_DISABLE_VERSION_CHECK=1` | The FlashInfer wheel is pinned to this fork and fails the stock version check |
| `LD_LIBRARY_PATH` | The venv's bundled shared objects (`PyNvVideoCodec`, `lib/`) followed by the CUDA 13.0 runtime |

## Known limits

- `max-num-seqs 16` is a scheduling ceiling only: requests beyond the KV
  capacity stay in the waiting queue (no error); when the running set itself
  runs out of KV blocks, vLLM preempts the lowest-priority request and
  recomputes it later.
- `--max-num-batched-tokens 4096` is also the multimodal encoder token budget
  and cache size: up to 4 full-size images (1024 tokens each) per scheduler
  step, with a per-prompt limit of 2 images.
- First start JIT-compiles FlashInfer/Triton kernels and captures CUDA graphs;
  it can take several minutes and there is no start timeout.

## Authentication and networking

`run` validates `VLLM_API_KEY` at startup and exits if it is unset, so the
server is never exposed unauthenticated.

It binds to `0.0.0.0:8000` by default. Both are overridable from
`/etc/llm-serv/<instance>.env` without touching `run` — set
`LLM_SERV_HOST=127.0.0.1` to keep it on the loopback, or `LLM_SERV_PORT=` to
move it out of the way of another instance. The reference deployment keeps the
engine on a private network and fronts it with an httpd reverse proxy that
maps per-user API keys onto this single backend key.

Note that `--trust-remote-code` executes Python shipped in the model
repository. Pin the model revision if the checkout is refreshed from upstream.
