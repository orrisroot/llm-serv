# vLLM nightly / RTX 3090 ×2 / Qwen4-35B-A3B W4A16

Serves **`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`** with a host-built vLLM
virtualenv and 2-way tensor parallelism (one rank per RTX 3090). The routed
experts are INT4 W4A16, the 20.5GB n-gram (PLE) table is FP8 and stays on NVMe
via Engram disk offload, and everything else is BF16. The engine is the latest
nightly wheel that supports Qwen4 (`0.35.0rc1.dev295+g438a55e58`, commit
`438a55e5`); the Qwen4-support PR merged after the 0.34.0 release, so a stable
PyPI release is not sufficient yet.

The defaults in `run` come from tuning on a 2× RTX 3090 configuration:
**MTP=3**, **max-num-seqs=16**, **max-num-batched-tokens=8192**, **async
scheduling on**, **BF16 KV at 262,144 context**. That leaves a 462,201-token
KV pool (1.76x) and measured ~165 tok/s prose / ~200 tok/s code single-stream.
The alternatives and their trade-offs are in [Tuning](#tuning).

## Target environment

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3090 ×2 (Ampere / sm_86, 24GiB each) |
| Driver / CUDA | Driver 580+; CUDA 13.x toolkit at `/usr/local/cuda` |
| Engine | vLLM nightly `0.35.0rc1.dev295+g438a55e58` (commit `438a55e5`), pinned |
| Runtime | venv at `<instance>/.venv`, Python 3.12, built with `uv` |
| Model | `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` (42.6GiB on disk; ~12.3GiB/GPU at TP2) |
| Host memory | Runtime overhead only; disk offload keeps the 20.5GB PLE table on NVMe (32GB+ recommended) |
| Disk | ~43GiB model + ~9GB venv + caches; allow ~70GB |
| Listen address | `0.0.0.0:8000` (API key required) |

The defaults assume a pair without an NVLink bridge: NCCL P2P is disabled and
tensor-parallel all-reduce uses the PCIe/SMP path. If the cards have a bridge,
set `LLM_NCCL_P2P=nvlink`. On a host where the cards are also on different NUMA
nodes, expect the all-reduce to dominate the decode step.

## Why this checkpoint and engine

### The official FP8 checkpoint does not fit the use case

The official `Qwen/Qwen4-35B-A3B-FP8` is 39.7GB of GPU weights plus a 20.5GB
n-gram table. On two 24GB cards the weights alone consume ~20GB/GPU, leaving
almost nothing for KV cache and activations; Ampere also has no native FP8
matmul, so the FP8 path is dequantized rather than fast. The W4A16 build keeps
the routed experts in INT4, reuses Qwen's FP8 PLE table byte-for-byte, and
leaves attention/vision/router/shared-expert weights in BF16. The n-gram table
is read from the checkpoint on NVMe (`--engram-config.disk_offload true`), so
it does not consume GPU or pinned host memory.

### Qwen4 on Ampere uses the Triton QSA path

Qwen4 interleaves 30 Gated DeltaNet layers with 10 Qwen Sparse Attention
(QSA) layers. On sm_86 the QSA layers select `QWEN4_EXP_QSA_TRITON`; the
FlashInfer QSA paths are for SM89/SM90/SM100/SM103. Two flags from the
Hopper/Blackwell recipe are therefore **not** used here:

- `--kv-cache-dtype nvfp4` — NVFP4 KV is not supported on sm_86.
- `--attention-config.indexer_kv_dtype fp8` — the QSA indexer's Triton FP8
  kernels require SM89+.

`--kv-cache-dtype fp8` does work on Ampere and is offered as an option for
long-context serving.

### The engine is pinned

Qwen4 support is vLLM PR
[#71659](https://github.com/vllm-project/vllm/pull/71659). The wheel used here
is the nightly build from commit `438a55e5` (version
`0.35.0rc1.dev295+g438a55e58`), which contains the Qwen4 model, the `qwen4`
renderer/parsers, Engram disk offload and the sm_86 Triton QSA path. Pin the
commit-specific wheel URL; a later nightly can change kernels or defaults.
When a stable release with Qwen4 support ships, prefer it and re-run the
quality and throughput checks below.

## Prerequisites

- The host is provisioned with the repo's service account, directories and
  template unit. See [Provisioning the host](../../README.md#provisioning-the-host),
  or follow [`docs/SETUP.md`](../../docs/SETUP.md).
- A CUDA toolkit at `/usr/local/cuda` and a driver that supports CUDA 13.x.
  The wheel bundles its CUDA 13.2 runtime; the driver must be 580+.
- `uv` for the account that builds the venv.
- The model checkpoint on local NVMe. Disk offload reads rows from it every
  step; a network filesystem is not suitable.

## Install

### Instance directory and runtime

Pick an instance name — `qwen4-35b-a3b` throughout this document — and create its
directory:

```sh
sudo install -d -m 0755 -o root -g root /opt/llm-serv/qwen4-35b-a3b
```

Build the venv at its **final** path (a venv bakes absolute paths into its
scripts, so it cannot be moved later):

```sh
sudo env "PATH=$PATH" UV_PYTHON_INSTALL_DIR=/opt/llm-serv/python \
  uv python install 3.12
sudo env "PATH=$PATH" UV_PYTHON_INSTALL_DIR=/opt/llm-serv/python \
  uv venv --python 3.12 --seed /opt/llm-serv/qwen4-35b-a3b/.venv

# Make the venv writable by you for the install, then restore ownership.
sudo chown -R "$USER" /opt/llm-serv/qwen4-35b-a3b/.venv

WHEEL='https://wheels.vllm.ai/438a55e584baa6e86181eff3ecc97b53a959a091/vllm-0.35.0rc1.dev295%2Bg438a55e58-cp38-abi3-manylinux_2_28_x86_64.whl'
uv pip install --python /opt/llm-serv/qwen4-35b-a3b/.venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu132 \
  --index-strategy unsafe-best-match "$WHEEL"

sudo chown -R root:llm-serv /opt/llm-serv/qwen4-35b-a3b/.venv
sudo chown -R root:root /opt/llm-serv/python
```

The wheel installs `vllm`, `vllm-rs`, torch 2.14.0+cu132 and FlashInfer. The
`--extra-index-url` selects the CUDA 13.2 torch build that matches the wheel;
without it pip may pick the PyPI CUDA 13.0 build.

Validate as the service account, outside any source checkout:

```sh
sudo -u llm-serv /opt/llm-serv/qwen4-35b-a3b/.venv/bin/python - <<'PY'
import torch, vllm
print("vllm", vllm.__version__, "| torch", torch.__version__,
      "| gpus", torch.cuda.device_count(), "| cap", torch.cuda.get_device_capability(0))
PY
```

Expected: vLLM `0.35.0rc1.dev295+g438a55e58`, two GPUs, capability `(8, 6)`.

### Model files

Fetch the checkpoint into the shared model store:

```sh
sudo env "PATH=$PATH" uvx hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE \
  --local-dir /opt/llm-serv/models/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE/
```

The download is 42.6GiB across 34 safetensors shards (23 W4A16 shards plus 11
FP8 PLE shards, plus metadata). Keep it on NVMe.

### Scripts and service

```sh
cd examples/vllm-rtx3090x2-qwen4-35b-a3b

sudo install -o root -g llm-serv -m 0750 run         /opt/llm-serv/qwen4-35b-a3b/run
sudo install -o root -g llm-serv -m 0640 env.example /etc/llm-serv/qwen4-35b-a3b.env
sudoedit /etc/llm-serv/qwen4-35b-a3b.env   # replace the placeholder with the real key

sudo systemctl enable --now llm-serv@qwen4-35b-a3b
sudo tail -f /var/log/llm-serv/qwen4-35b-a3b-stderr.log
```

The installed env file should differ from `env.example` **only** in
`VLLM_API_KEY`: leave the tuning lines commented out. The tuned defaults live
in `run`, so the env file remains an API-key-only file unless you deliberately
override something.

The shared `llm-serv@.service` template sets `PrivateTmp=true`. No
per-instance drop-in is needed: engine multiprocessing sockets and JIT scratch
files stay under the service's private `/tmp` and do not accumulate in the
host's `/tmp`.

The first start compiles the sm_86 Triton/QSA kernels and the FlashInfer
sampling module. A first start with a cold cache takes about **7 minutes**
(FlashInfer JIT + Qwen4 QSA warmup); later restarts take about **4 minutes**
because the service's `$HOME` (`/var/lib/llm-serv/qwen4-35b-a3b`) keeps the
caches under `.triton` and `.cache`.

## Configuration rationale

| Flag / env | Default | Rationale |
| --- | --- | --- |
| `--tensor-parallel-size` | 2 | One rank per 24GB card; the `run` derives it from `CUDA_VISIBLE_DEVICES` |
| `--gpu-memory-utilization` | 0.94 | Weights 12.3GiB/GPU, then KV/activations; measured ~22.1GiB under load |
| `--max-model-len` | 262144 | Native 1M is not reachable with BF16 KV on 24GB; 256K leaves a 1.76x pool |
| `--kv-cache-dtype` | `auto` (BF16) | Fastest default; `fp8` grows the pool ~1.7x and enables 491,520 context at ~10% cost |
| `--max-num-seqs` | 16 | Balanced KV (462k) vs short-request throughput; 32 cuts the pool to ~291k |
| `--max-num-batched-tokens` | 8192 | Scheduler budget; 16384 improves long-prompt TTFT but cuts the pool to ~343k |
| `--async-scheduling` | on | Overlaps host work with the next GPU step; measured slightly better in this configuration |
| `--engram-config.disk_offload true` | on | Keeps the 20.5GB PLE table on NVMe; only the rows for each step are read |
| `--speculative-config` | MTP, 3 tokens | Best single-stream setting here (Qwen's recipe value); 0 disables |
| `--disable-custom-all-reduce` | on | Pairs with the consumer-PCIe/NCCL setup; avoids the custom all-reduce path |
| `LLM_NCCL_P2P=off` → `NCCL_P2P_DISABLE=1` / `NCCL_CUMEM_ENABLE=0` | on | No NVLink bridge; `nvlink` switches to `NCCL_P2P_LEVEL=NVL` |
| `--limit-mm-per-prompt` | `{"image":4,"video":0}` | Images on; video enlarges the encoder cache and is off by default |
| `--tool-call-parser qwen4` / `--reasoning-parser qwen4` | on | Native Qwen4 tool/reasoning parsing |
| `VLLM_USE_RUST_FRONTEND=1` | on | The wheel's Rust frontend carries the Qwen4 renderer, tokenizer and parsers |
| `LLM_REASONING_EFFORT` / `LLM_ENABLE_THINKING` | unset | Default chat-template kwargs for requests that do not set their own; `none`/`off` disables thinking |

Deliberately **not** used: `--kv-cache-dtype nvfp4`,
`--attention-config.indexer_kv_dtype fp8`, and any `--quantization` override.
The checkpoint already declares compressed-tensors W4A16 for the experts and
FP8 for the PLE table; vLLM resolves them to `MarlinExperts` and
`Qwen4ExpPLEFp8EmbeddingMethod` on sm_86.

## Tuning

Reference measurements on a 2× RTX 3090 configuration: TP2, no NVLink,
262,144 context unless noted, thinking off, 256-token completions,
non-thinking sampling (temperature 0.7, top_p 0.8, top_k 20, presence penalty
1.5).
Single values are decode tok/s; 4-stream is the total across four concurrent
requests; stress is 16 or 32 concurrent requests with 128-token outputs.
Run-to-run variation is a few percent; 4-stream is the noisiest.

| Variant | KV pool | Single prose | Single code | 4-stream | Notes |
| --- | --- | --- | --- | --- | --- |
| MTP=0 | 500k | 103 | 103 | 290 | No speculative decoding; baseline |
| MTP=1 | 500k | 138 | 150 | 350-379 | Original community default |
| MTP=2 | ~480k | 163 | 188 | 368 | Good balance |
| MTP=3 | 462k | 150-164 | 200-205 | 343-351 | **Chosen**: best single-stream |
| MTP=3 + async | 462k | 165-167 | 197-202 | 327-357 | **Chosen**: 16-stream 657 tok/s |
| MTP=3 + max-seqs 32 + async | 290k | 171-173 | 217 | 328 | 32-stream 619 tok/s, but 1.11x KV |
| MTP=3 + batched 16384 | 343k | 154-160 | 202 | 328 | 23k-token needle 3.95s; less KV |
| MTP=3 + FP8 KV, 491,520 | 628k | 138-142 | 180 | 310 | 23k needle 3.72s; ~10% slower |

The chosen defaults are the first two rows in bold: `MTP=3`, `async` on,
`max-num-seqs=16`, `max-num-batched-tokens=8192`, `BF16 KV`, 262,144 context.
This keeps a 462,201-token KV pool (1.76x), 165 tok/s prose and 200 tok/s code
single-stream, and 657 tok/s aggregate at 16 concurrent short requests.

A repeat against the installed systemd service measured 134-147 tok/s prose
and 176 tok/s code single-stream, with 16-stream aggregate 659 tok/s and a
461,215-token KV pool. Single-stream moves by a few percent with GPU clocks;
the aggregate throughput and KV pool were stable.

### What the alternatives are for

- **Long context:** set `LLM_KV_CACHE_DTYPE=fp8` and
  `LLM_MAX_MODEL_LEN=491520`. Measured KV pool 628,597 tokens (1.28x) and
  ~10% lower single-stream speed. The full 1M native context is not reachable
  on two 24GB cards; NVFP4 KV needs Hopper/Blackwell.
- **Short-request throughput:** set `LLM_MAX_NUM_SEQS=32`. Measured 16-stream
  631 tok/s and 32-stream 619 tok/s, but the KV pool falls to 290,723 tokens
  (1.11x) because the larger CUDA-graph capture set consumes memory.
- **Long prompts / prefill:** set `LLM_MAX_NUM_BATCHED_TOKENS=16384`. A
  23,356-token needle request completed in 3.95s instead of ~5.3s, at the cost
  of a 342,955-token KV pool.
- **No speculative decoding:** set `LLM_MTP_TOKENS=0` for A/B measurements.
  MTP=3 is worth roughly +50% single-stream in this configuration.

The checkpoint author's reference numbers on a 2× RTX 3090 box with an NVLink
bridge are 163.8 tok/s prose / 187.1 tok/s code single-stream and 499-572
tok/s at four streams. The native nightly with MTP=3 reaches ~165 / ~200
single-stream without a bridge; the remaining four-stream gap is consistent
with a cross-NUMA PCIe path and NCCL P2P being disabled.

### Quality notes

The W4A16 checkpoint is an unofficial, data-free round-to-nearest INT4 build
of the routed experts. The author's published checks against Qwen's FP8
release: mean NLL **0.979** vs 0.987 (PPL 2.66 vs 2.68), top-1 next-token
agreement 92.7%, and the chat/image/tool-call gates pass. This is a sanity
bound, not a BF16 baseline; measure your own workload before relying on it
for accuracy-sensitive work. The checkpoint card has the full method and
per-text results.

## Verification

```sh
source <(sudo cat /etc/llm-serv/qwen4-35b-a3b.env)

curl -sf http://127.0.0.1:8000/health

curl -s http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer ${VLLM_API_KEY}"

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer ${VLLM_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Give me three primes above 100."}],"max_tokens":128,"reasoning_effort":"none"}'
```

The OpenAI-style top-level `reasoning_effort` field accepts `none` to disable
thinking; `off` is the model card's chat-template spelling and is rejected by
the top-level field. To use `off`, pass it as a template kwarg
(`"chat_template_kwargs":{"reasoning_effort":"off"}`) or set
`LLM_REASONING_EFFORT=off` in the env file, which the `run` script forwards
as a default template kwarg.

Expected startup lines in the log:

```text
Resolved architecture: Qwen4MoeForConditionalGeneration
Defaulting to tokenizer_mode='qwen4' for Qwen4MoeForConditionalGeneration
QWEN4_EXP_QSA_TRITON   language_model.model.layers.[3-39 (10)].self_attn
MarlinExperts [w=int4, a=none]   language_model.model.layers.[0-39].mlp.experts.routed_experts
Qwen4ExpPLEFp8EmbeddingMethod   language_model.model.layers.[1].ple.ple_embedding.ngram_embedding
OpenAI server is ready to accept requests
```

`enable_auto_tool_choice` logs a warning in the Rust frontend ("currently has
no effect"); the `qwen4` tool parser is still loaded and tool calls work. The
warning is expected.

## Operational notes

- **Port and authentication.** The server listens on `LLM_SERV_PORT` (default
  8000); set `LLM_SERV_HOST=127.0.0.1` to keep it on the loopback. The API key
  lives in `/etc/llm-serv/qwen4-35b-a3b.env` and is never passed on the command line.
- **Private /tmp.** The shared template sets `PrivateTmp=true`; engine
  multiprocessing sockets and JIT scratch files live under the service's
  private `/tmp`, not the host's.
- **Restart.** `systemctl restart llm-serv@qwen4-35b-a3b`. The service's `$HOME`
  (`/var/lib/llm-serv/qwen4-35b-a3b`) keeps the FlashInfer/Triton caches, so only the
  first start pays the full compile; later restarts are ~4 minutes.
- **Logs.** `/var/log/llm-serv/qwen4-35b-a3b-{stdout,stderr}.log`. The journal only
  records start/stop events.
- **Model replacement.** Stop the instance, swap the checkpoint directory,
  and start it again. Do not modify the safetensors files while the server is
  running: disk offload reads them every step and fails on truncation.
- **Warm the PLE files (optional).** The first request after a cold boot may
  read PLE rows from disk. With enough host RAM, reading the shards once puts
  them in page cache:
  `cat /opt/llm-serv/models/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE/model-fp8-ple-*.safetensors > /dev/null`.
- **No NVLink.** Keep `LLM_NCCL_P2P=off`. If a bridge is fitted, set
  `LLM_NCCL_P2P=nvlink`; the reference no-bridge vs bridge delta was about
  12% single-stream and roughly 2× TTFT on a 9K prompt.
- **Video.** Set `LLM_LIMIT_MM_PER_PROMPT='{"image":4,"video":1}'` if video
  input is needed; the encoder cache grows accordingly.
- **Async scheduling.** On by default with the pinned nightly. If you move to
  an engine without the flag, set `LLM_ASYNC_SCHEDULING=false`.

## Sources

- Model: <https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE>
- Checkpoint author's launcher and measurements: <https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090>
- vLLM Qwen4 support: <https://github.com/vllm-project/vllm/pull/71659>
- vLLM recipe: <https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B>
- vLLM Qwen4 day-0 post: <https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b>
- Base model: <https://huggingface.co/Qwen/Qwen4-35B-A3B>
- Nightly wheels: <https://wheels.vllm.ai/nightly/>

## Authentication and networking

`run` validates `VLLM_API_KEY` at startup and exits if it is unset. It binds
to `0.0.0.0:8000` by default; both are overridable from
`/etc/llm-serv/<instance>.env` without touching `run` — set
`LLM_SERV_HOST=127.0.0.1` to keep it on the loopback, or `LLM_SERV_PORT=` to
move it out of the way of another instance. On a host where port 8000 is not
reachable from the client network, use an SSH tunnel:

```sh
ssh -N -L 8000:127.0.0.1:8000 <gpu-host>
```
