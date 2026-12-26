# llm-serv

A minimal framework for running LLM inference servers as **systemd services** on a local GPU machine.

Everything that depends on the engine (llama.cpp, vLLM, ...) or the model is confined to a single launch script named `run`. The systemd unit itself is an engine-agnostic template: adding a new engine or model never requires touching the unit file.

## Design principles

1. **One template unit covers every configuration.** Instantiating `llm-serv@.service` is all it takes to bring up a new engine or model.
2. **Launch flags live in `run`.** Reading `run` shows the exact command line an instance starts with. A few tuning values (GPU split, context, memory) can be overridden from the env file.
3. **Only secrets live in `EnvironmentFile`.** API keys go to `/etc/llm-serv/<instance>.env` and are never tracked in this repository.
4. **Logs stay out of the journal.** Inference servers are chatty, so output goes to dedicated files managed by logrotate.

## Repository layout

```
README.md
docs/SETUP.md                           End-to-end setup walkthrough
etc/                                    ← Installed to the host as-is
  systemd/system/llm-serv@.service        Template unit
  logrotate.d/llm-serv                    Log rotation policy
  tmpfiles.d/llm-serv.conf                Creates /var/log/llm-serv at boot
examples/                               ← Reference configurations, meant to be copied
  llama-v100-qwen3.8-27b/
    README.md                             Assumptions, benchmarks, and rationale
    run                                   Launch script
    env.example                           Environment file template
  vllm-l40sx8-deepseek-v4-flash-0731/
    README.md                             Assumptions and rationale for this setup
    run                                   Launch script
    env.example                           Environment file template
  vllm-l40sx8-deepseek-v4-flash-vision-exp/
    README.md                             Assumptions and rationale for this setup
    run                                   Launch script
    env.example                           Environment file template
    patches/                              Patch applied to the vLLM wheel at install
  vllm-v100x2-qwen3.8-27b/
    README.md                             Assumptions, benchmarks, and rationale
    run                                   Launch script
    env.example                           Environment file template
  sglang-v100x2-qwen3.8-27b/
    README.md                             Assumptions, benchmarks, and rationale
    run                                   Launch script
    env.example                           Environment file template
  vllm-rtx3090x2-qwen3.8-27b/
    README.md                             Assumptions, benchmarks, and rationale
    run                                   Launch script
    env.example                           Environment file template
  vllm-rtx3090x2-qwen4-35b-a3b/
    README.md                             Assumptions, benchmarks, and rationale
    run                                   Launch script
    env.example                           Environment file template
  speaches-rtx3090-whisper-large-v3-turbo/
    README.md                             Assumptions, benchmarks, and rationale
    run                                   Launch script
    env.example                           Environment file template
  vllm-omni-rtx3090-qwen3-tts/
    README.md                             Assumptions, benchmarks, and rationale
    run                                   Launch script
    env.example                           Environment file template
  vllm-h100x1-qwen3.8-27b/
    README.md                             Assumptions, benchmarks, and rationale
    run                                   Launch script
    env.example                           Environment file template
  strata-v100x3-qwen3.8-flash-next/
    README.md                             Assumptions, benchmarks, and rationale
    run                                   Launch script
    env.example                           Environment file template
    bench.py                              Prompt / decode speed probe
    stress.py                             Concurrent-throughput probe
  sfnx-v100x3-qwen3.8-flash-next/
    README.md                             Assumptions, benchmarks, and rationale
    run                                   Launch script
    env.example                           Environment file template
    bench.py                              Prompt / decode speed probe
    stress.py                             Concurrent-throughput probe
  sfnx-v100x3-mistral-5-nano/
    README.md                             Assumptions, benchmarks, and rationale
    run                                   Launch script
    env.example                           Environment file template
    bench.py                              Prompt / decode speed probe
    stress.py                             Concurrent-throughput probe
```

Every file under `etc/` is installed to the identical path on the host, and holds the engine-independent base. Engine-specific pieces live under `examples/` and are copied into place at deploy time.

Directories that only need to exist — `/opt/llm-serv`, `/etc/llm-serv`, `/var/log/llm-serv` — are created with the right ownership in [Provisioning the host](#provisioning-the-host).

### Deployment mapping

| Repository path | Host path | Ownership / mode |
| --- | --- | --- |
| `etc/systemd/system/llm-serv@.service` | same | `0644 root:root` |
| `etc/logrotate.d/llm-serv` | same | `0644 root:root` |
| `etc/tmpfiles.d/llm-serv.conf` | same | `0644 root:root` |
| `examples/<name>/run` | `/opt/llm-serv/<instance>/run` | `0750 root:llm-serv` |
| `examples/<name>/env.example` | `/etc/llm-serv/<instance>.env` | `0640 root:llm-serv` |
| (untracked) | `/opt/llm-serv/models/` | shared model store |
| (created by tmpfiles.d) | `/var/log/llm-serv/` | `0750 root:root` |
| (created by systemd) | `/var/lib/llm-serv/<instance>/` | `0755 llm-serv:llm-serv` |

## Provisioning the host

These steps are shared by every instance and only need to be done once. They are written for a normal account with `sudo`.

### Service user

All engines run as a dedicated unprivileged system account with no home directory and no login shell:

```sh
sudo useradd --system --no-create-home --home-dir /var/lib/llm-serv --shell /usr/sbin/nologin llm-serv
```

`--home-dir /var/lib/llm-serv` keeps the passwd entry aligned with the per-instance `$HOME` the service provides via `StateDirectory` (see the template unit), instead of a phantom `/home/llm-serv`. The directory is not created here.

If the NVIDIA device nodes on the host are not world-accessible, add the account to the group that owns `/dev/nvidia*` as well.

### Directories

```sh
sudo install -d -m 0755 -o root -g root /opt/llm-serv /opt/llm-serv/models
sudo install -d -m 0750 -o root     -g llm-serv /etc/llm-serv
```

The log directory is created by `tmpfiles.d` in the next step.

### Tooling

Every example uses [`uv`](https://docs.astral.sh/uv/) — to fetch models with `uvx hf download`, and in some cases to build the engine's runtime environment. Install it for the account that runs the setup, not for root:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

It lands in `~/.local/bin`, which `sudo` drops from the path. Commands that write into `/opt` therefore run it as `sudo env "PATH=$PATH" uv ...`.

### Base files

```sh
sudo install -m 0644 etc/systemd/system/llm-serv@.service /etc/systemd/system/
sudo install -m 0644 etc/logrotate.d/llm-serv             /etc/logrotate.d/
sudo install -m 0644 etc/tmpfiles.d/llm-serv.conf         /etc/tmpfiles.d/

sudo systemd-tmpfiles --create /etc/tmpfiles.d/llm-serv.conf   # creates the log dir now
sudo systemctl daemon-reload
```

`systemd-tmpfiles --create` creates the log directory now; later boots handle it automatically. `daemon-reload` is only needed here, when the template unit itself is installed or changed.

## Instance conventions

Running `systemctl start llm-serv@<instance>` expands `%i` in the template unit to `<instance>`, which resolves to:

| Item | Path |
| --- | --- |
| Working directory | `/opt/llm-serv/<instance>/` |
| Entry point | `/opt/llm-serv/<instance>/run` |
| Environment file | `/etc/llm-serv/<instance>.env` (prefixed with `-`, so it is optional) |
| Listen address | `LLM_SERV_HOST` / `LLM_SERV_PORT` in that env file, defaulting to `0.0.0.0:8000` |
| stdout / stderr | `/var/log/llm-serv/<instance>-stdout.log` / `-stderr.log` |
| Engine binary | `/opt/llm-serv/<instance>/bin/` (convention only; the path is referenced from `run`) |
| `$HOME` | `/var/lib/llm-serv/<instance>/` — created by systemd, where engines put their caches |

`<instance>` is an arbitrary identifier — an engine name (`llama`) or an engine-plus-model name (`llama-qwen3`) both work. To run multiple configurations side by side, give them distinct instance names and set `LLM_SERV_PORT=` in each env file.

Services run as the dedicated `llm-serv` user, so model files and engine binaries must be readable by that user.

## Adding a new configuration

1. Copy the closest match from `examples/` and adjust `run` (model paths, engine-specific flags), setting tuning values like GPU split and context in the env file.
2. Create the instance directory: `sudo install -d -m 0755 -o root -g root /opt/llm-serv/<instance>`.
3. Install `run` to `/opt/llm-serv/<instance>/run` (`0750 root:llm-serv`).
4. Create `/etc/llm-serv/<instance>.env` (`0640 root:llm-serv`) for the API key, and for `LLM_SERV_HOST`/`LLM_SERV_PORT` if the defaults do not suit.
5. Start it with `sudo systemctl enable --now llm-serv@<instance>`. No `daemon-reload` is needed, since the unit itself is unchanged.

To keep the configuration in this repository as well, add it under `examples/<engine>-<hardware>-<model>/` and document its assumptions — GPU layout, CUDA version, model, and how the engine binary was built — in a `README.md` alongside it.

## Shared resource limits and restart policy

These are applied uniformly to every instance by the template unit.

| Setting | Value | Rationale |
| --- | --- | --- |
| `TasksMax` | infinity | Lifts the thread-count limit for inference engines |
| `LimitNOFILE` | 65536:524288 | Raises the soft limit for a keep-alive HTTP server, keeping the default hard limit |
| `LimitMEMLOCK` | infinity | Page-locked memory for `--mlock` and RDMA/GPUDirect paths |
| `Restart` / `RestartSec` | on-failure / 10s | Restart only on abnormal exit |
| `StartLimitBurst` / `IntervalSec` | 3 / 300s | Give up after 3 failures within 300 seconds |
| `TimeoutStopSec` | 120s | SIGKILL 120 seconds after SIGTERM |
| `KillMode` | mixed | SIGTERM reaches the engine only, so multi-process engines stop their own workers |
| `UMask` | 0027 | Log files created `0640` rather than `0644` |
| `PrivateTmp` | true | Keeps engine sockets and JIT scratch files out of the host `/tmp` |
| `StateDirectory` / `HOME` | `llm-serv/%i` | Gives the home-less service account a writable `$HOME` for engine caches |
| `After=` | `network-online.target`, `nvidia-persistenced.service` | Start after the GPU driver is initialized |

There is no start timeout: a slow model load simply takes as long as it takes.

The template sets no memory cap. Weights and KV cache live in VRAM, so what a running instance holds in host memory is process overhead plus the memory-mapped weight file, and those file pages are reclaimable — a `MemoryMax=` would mostly add a way for the cgroup OOM killer to kill a healthy server. On a shared host where the engine must be boxed in, add one per instance.

### Per-instance overrides

Any unit setting can be changed for a single instance without touching the template:

```sh
sudo systemctl edit llm-serv@<instance>
```

```ini
[Service]
MemoryMax=96G
```

This writes `/etc/systemd/system/llm-serv@<instance>.service.d/override.conf`, which survives updates to the template unit.

## Logging

- Destination: `/var/log/llm-serv/<instance>-stdout.log` and `<instance>-stderr.log`
- Rotation: monthly, 120 generations (~10 years), gzip compressed
- `copytruncate` is used: systemd's `append:` holds the file open, so the log must be truncated in place rather than renamed.

The directory is created by `etc/tmpfiles.d/llm-serv.conf`, which runs early in boot. `LogsDirectory=` in the unit would be too late, since systemd opens the log files before a unit's exec directories exist.

### Ownership and permissions

Logs are root-owned end to end and are read with `sudo`: the directory is `0750 root:root`, the files inside `0640 root:root`. systemd opens them while still privileged and hands the descriptors to the service, so the `llm-serv` account needs no access here.

`UMask=0027` in the unit sets the file mode, and the rotated `.gz` copies inherit it. The logrotate stanza has no `create` directive because `copytruncate` never recreates the live file, and no `su` directive because rotation must run as root to truncate root-owned files.

Checking on a running instance:

```sh
systemctl status llm-serv@<instance>
sudo tail -f /var/log/llm-serv/<instance>-stderr.log
```

The journal only records service start/stop events; inference server output is not duplicated there.

## Setup

[`docs/SETUP.md`](docs/SETUP.md) walks through a bare host to a verified endpoint in order, including engine build, model download, verification, and troubleshooting. The sections above are the reference material behind it; each example's `README.md` covers the parts specific to that engine and hardware.

## Operational notes

- Real API keys are never tracked here. `examples/` only ships templates (`env.example`).
- Model weights and engine binaries are untracked as well. Models belong under `/opt/llm-serv/models/` and are shared across instances; engine binaries are per-instance, and the build procedure is documented in each example.

## Available examples

| Directory | Engine | Hardware | Model |
| --- | --- | --- | --- |
| [`examples/llama-v100-qwen3.8-27b`](examples/llama-v100-qwen3.8-27b) | llama.cpp (FORCE_MMQ build) | Tesla V100 32GB ×2 / ×3 / CUDA 12.8 | Qwen3.8 27B (GGUF, UD-Q8_K_XL, multimodal) |
| [`examples/vllm-l40sx8-deepseek-v4-flash-0731`](examples/vllm-l40sx8-deepseek-v4-flash-0731) | vLLM (`vllm-deepseek-v4-sm89` fork) | L40S ×8 / CUDA 13.2 | DeepSeek V4 Flash 0731 |
| [`examples/vllm-l40sx8-deepseek-v4-flash-vision-exp`](examples/vllm-l40sx8-deepseek-v4-flash-vision-exp) | vLLM (`vllm-deepseek-v4-sm89` fork, vision7) | L40S ×8 / CUDA 13.2 | DeepSeek V4 Flash Vision Exp |
| [`examples/vllm-v100x2-qwen3.8-27b`](examples/vllm-v100x2-qwen3.8-27b) | vLLM (`1Cat-vLLM` fork) | V100 32GB ×2 / CUDA 12.8 | Qwen3.8 27B (FP8) |
| [`examples/sglang-v100x2-qwen3.8-27b`](examples/sglang-v100x2-qwen3.8-27b) | SGLang (`sglang-V100` fork) | V100 32GB ×2 / CUDA 12.8 | Qwen3.8 27B (FP8) |
| [`examples/strata-v100x3-qwen3.8-flash-next`](examples/strata-v100x3-qwen3.8-flash-next) | Strata (CUDA 12 engine, layer split) | V100 32GB ×3 / driver 580 | Qwen3.8-Flash-Next (IQ3_S MoE) |
| [`examples/sfnx-v100x3-qwen3.8-flash-next`](examples/sfnx-v100x3-qwen3.8-flash-next) | sFNX (every-layer split) | V100 32GB ×3 / CUDA 12.9 | Qwen3.8-Flash-Next (UD-Q4_K_XL) |
| [`examples/sfnx-v100x3-mistral-5-nano`](examples/sfnx-v100x3-mistral-5-nano) | sFNX (every-layer split) | V100 32GB ×3 / CUDA 12.9 | Mistral 5 Nano (NemoChonk 95B A7B, UD-Q4_K_XL) |
| [`examples/vllm-rtx3090x2-qwen3.8-27b`](examples/vllm-rtx3090x2-qwen3.8-27b) | vLLM (`vllm-backport` fork) | RTX 3090 ×2 (Ampere) / CUDA 13.x | Qwen3.8 27B (AWQ W4A16, Marlin W4A16) |
| [`examples/vllm-rtx3090x2-qwen4-35b-a3b`](examples/vllm-rtx3090x2-qwen4-35b-a3b) | vLLM (pinned nightly wheel) | RTX 3090 ×2 (Ampere sm_86) / CUDA 13.3 | Qwen4 35B A3B (W4A16 INT4 experts + FP8 PLE, disk offload) |
| [`examples/speaches-rtx3090-whisper-large-v3-turbo`](examples/speaches-rtx3090-whisper-large-v3-turbo) | Speaches (faster-whisper / CTranslate2) | RTX 3090 24GB ×1 (Ampere sm_86) / CUDA 12 runtime | Whisper large-v3-turbo (CT2, INT8/FP16) |
| [`examples/vllm-omni-rtx3090-qwen3-tts`](examples/vllm-omni-rtx3090-qwen3-tts) | vLLM-Omni (0.34.0) | RTX 3090 24GB ×1 (Ampere sm_86) / CUDA 13.0 | Qwen3-TTS 1.7B CustomVoice (BF16) |
| [`examples/vllm-h100x1-qwen3.8-27b`](examples/vllm-h100x1-qwen3.8-27b) | vLLM (stock pip wheel) | H100 80GB ×1 (Hopper sm_90) / CUDA 13.4 | Qwen3.8 27B (FP8) |
