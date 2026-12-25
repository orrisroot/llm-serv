# vLLM-Omni / RTX 3090 / Qwen3-TTS 1.7B CustomVoice

Serves OpenAI-compatible text-to-speech on a single RTX 3090 through
[vLLM-Omni](https://github.com/vllm-project/vllm-omni) with
`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`. The instance is `qwen3-tts` and
listens on its own port.

Qwen3-TTS is an Apache-2.0 TTS family with ten languages (including Japanese),
nine predefined voices, and optional style/emotion instructions. The 1.7B
CustomVoice checkpoint is served by vLLM-Omni's two-stage talker + codec
pipeline, which fits on a 24GB card and exposes the standard
`/v1/audio/speech` API.

## Target environment

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3090 24GB (Ampere / sm_86) |
| CUDA | CUDA 13.0 wheels bundled in the venv; the host needs a driver that supports CUDA 13.x |
| Engine | vLLM `0.34.0` + vLLM-Omni `0.34.0` (prebuilt wheels) |
| Runtime | Python 3.12 venv at `<instance>/.venv`, built with `uv` |
| Model | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (`0c0e3051`, ~4.5GB on disk) |
| VRAM | ~8GB, plus ~0.35GB of CUDA-graph memory |
| Disk | ~20GB for the venv plus ~4.5GB for the model |
| Listen address | `0.0.0.0:8002` (API key required) |

## Layout

The instance is self-contained. vLLM-Omni is installed from release wheels, so
there is no engine source checkout; the model lives in the shared model store:

```text
/opt/llm-serv/qwen3-tts/
  run
  .venv/

/opt/llm-serv/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice/
```

## Why this model and engine

### Qwen3-TTS covers the useful TTS modes

- **CustomVoice** (this instance): nine predefined voices with optional
  `instructions` for style and emotion.
- **VoiceDesign**: a voice described in natural language.
- **Base**: voice cloning from a short reference clip and its transcript.

Each checkpoint is served by a separate process; switch modes by pointing
`LLM_MODEL_PATH` at the matching checkpoint and restarting. The CustomVoice
checkpoint is the best default for a general-purpose endpoint.

The model's native output is 24kHz. The API can return WAV, MP3, FLAC, PCM,
Opus or AAC, and supports `speed` from 0.25 to 4.0. Streaming PCM is available
for low-latency playback.

### vLLM-Omni gives the OpenAI audio API

The server is `vllm serve <model> --omni`, with the same authentication and
request shape as the OpenAI `/v1/audio/speech` endpoint. That is what LiteLLM
needs to expose it as an `audio_speech` model.

The bundled `qwen3_tts.yaml` deploy config runs the talker and codec as two
stages on one GPU, each requesting 30% of the card. On a 24GB 3090 the two
stages and the codec overhead fit comfortably.

Both stages replay captured CUDA graphs. The talker's decode step is captured
as full and piecewise graphs, and the codec keeps its own Code2Wav graph rather
than running the decoder convolutions eagerly on every chunk. This is the
engine's default and the fast path for this model; `run` passes the same
setting explicitly so a host-level env file cannot quietly fall back to eager.

## Prerequisites

- The host is provisioned with the repo's service account, directories and
  template unit. See [Provisioning the host](../../README.md#provisioning-the-host),
  or follow [`docs/SETUP.md`](../../docs/SETUP.md) for the whole procedure in
  order.
- A driver that exposes the 3090 and supports CUDA 13.x; check `nvidia-smi`.
- `ffmpeg` and `libsndfile` for compressed audio output:

  ```sh
  sudo apt-get install -y ffmpeg libsndfile1      # Debian / Ubuntu
  # or: sudo dnf install -y ffmpeg-free libsndfile # Fedora / RHEL / Rocky with EPEL
  ```

- `uv` for the account that builds the runtime. See
  [Tooling](../../README.md#tooling).

The instance name is `qwen3-tts` throughout this document.

## Building the runtime

vLLM and vLLM-Omni are installed as matching release wheels; no compiler or
engine checkout is required.

```sh
sudo install -d -m 0755 -o root -g root /opt/llm-serv/qwen3-tts

sudo env "PATH=$PATH" UV_PYTHON_INSTALL_DIR=/opt/llm-serv/python \
  uv venv --python 3.12 --seed /opt/llm-serv/qwen3-tts/.venv
sudo chown -R "$USER" /opt/llm-serv/qwen3-tts/.venv

sudo env "PATH=$PATH" VIRTUAL_ENV=/opt/llm-serv/qwen3-tts/.venv \
  uv pip install vllm==0.34.0 --torch-backend=cu130
sudo env "PATH=$PATH" VIRTUAL_ENV=/opt/llm-serv/qwen3-tts/.venv \
  uv pip install vllm-omni==0.34.0

# Precompiled FlashInfer kernels for the bundled FlashInfer version. The host
# has no nvcc/ninja, so fetch the cubin and cu130 JIT cache instead of
# compiling at startup. This contacts flashinfer.ai/whl.
sudo env "PATH=$PATH" VIRTUAL_ENV=/opt/llm-serv/qwen3-tts/.venv \
  /opt/llm-serv/qwen3-tts/.venv/bin/vllm download-kernels

sudo env "PATH=$PATH" VIRTUAL_ENV=/opt/llm-serv/qwen3-tts/.venv \
  uv pip check
```

The first install downloads PyTorch and the vLLM CUDA wheels; allow 10-20
minutes. Keep the vLLM and vLLM-Omni versions aligned: a major/minor mismatch
logs a warning and can break `--omni`. Without the kernel download, vLLM logs
`FlashInfer kernels are disabled` and falls back to a slower path.

Validate as the service account, outside any source checkout:

```sh
sudo -u llm-serv /opt/llm-serv/qwen3-tts/.venv/bin/python - <<'PY'
from importlib.metadata import version
import torch
print("vllm", version("vllm"))
print("vllm-omni", version("vllm-omni"))
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
PY
```

Then restore ownership:

```sh
sudo chown -R root:llm-serv /opt/llm-serv/qwen3-tts/.venv
sudo chown -R root:root /opt/llm-serv/python
```

## Model files

Fetch the CustomVoice checkpoint into the shared model store. Pin the revision
so a later upload cannot change the weights under a running service:

```sh
sudo install -d -m 0755 -o root -g root /opt/llm-serv/models/Qwen

sudo env "PATH=$PATH" uvx hf download Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --revision 0c0e3051f131929182e2c023b9537f8b1c68adfe \
  --local-dir /opt/llm-serv/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice/
```

The download is about 4.5GB and includes the `speech_tokenizer/` subdirectory;
keep it intact. Confirm the service account can read the config:

```sh
sudo -u llm-serv test -r \
  /opt/llm-serv/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice/config.json \
  && echo readable
```

## Installation

### Scripts

```sh
cd examples/vllm-omni-rtx3090-qwen3-tts

sudo install -o root -g llm-serv -m 0750 run         /opt/llm-serv/qwen3-tts/run
sudo install -o root -g llm-serv -m 0640 env.example /etc/llm-serv/qwen3-tts.env
sudoedit /etc/llm-serv/qwen3-tts.env   # replace the placeholder with the real key
```

The deployed env file normally differs from `env.example` only in
`VLLM_API_KEY`; host/port, GPU, model path and stage overrides come from `run`.
Leave graph capture alone unless you are debugging a capture failure; the
override only exists to force eager temporarily, and eager is not the
configured default.

### Start

```sh
sudo systemctl enable --now llm-serv@qwen3-tts
```

The first start loads the talker and codec, compiles the talker, warms the JIT
kernels and captures CUDA graphs. It took about seven minutes to `/health` on
the reference 3090; there is no start timeout:

```sh
sudo tail -f /var/log/llm-serv/qwen3-tts-stderr.log
```

Wait for the listen line, then check `/health`. The compile and JIT caches are
written under the service's `$HOME` (the unit's `StateDirectory`).

## Verification

```sh
source <(sudo cat /etc/llm-serv/qwen3-tts.env)

curl -sf http://127.0.0.1:8002/health

curl -s http://127.0.0.1:8002/v1/models \
  -H "Authorization: Bearer ${VLLM_API_KEY}"

curl -s http://127.0.0.1:8002/v1/audio/voices \
  -H "Authorization: Bearer ${VLLM_API_KEY}"
```

Generate Japanese speech:

```sh
curl -sS http://127.0.0.1:8002/v1/audio/speech \
  -H "Authorization: Bearer ${VLLM_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-tts",
    "input": "こんにちは。今日は良い天気ですね。",
    "voice": "vivian",
    "language": "Japanese",
    "response_format": "wav"
  }' \
  --output /tmp/qwen3-tts-ja.wav

file /tmp/qwen3-tts-ja.wav
```

Measured on the reference 3090, warm cache, median of five requests per text:

| Workload | Wall | Audio | RTF |
| --- | --- | --- | --- |
| Short Japanese (1 sentence) | 0.22s | 1.0s | 0.21 |
| Medium Japanese (2 sentences) | 0.59s | 3.7s | 0.16 |
| Long Japanese (5 sentences) | 2.19s | 14.8s | 0.15 |

Throughput is steady at about 0.012s per 83ms codec frame once the request is in
flight, so RTF stays near 0.15 and the absolute time grows with the text. Short
inputs sit higher because fixed per-request overhead dominates.

| Startup / first request | Measured |
| --- | --- |
| Startup to `/health` | ~411s |
| First TTS request after that start | ~2.2s |

Startup is dominated by the talker's torch.compile (39s), the JIT kernel warmup
(43s) and graph capture; the model itself loads in about 10s. Doing that work at
start keeps the first request as fast as any other.

### Voice and language fields

- `voice`: `vivian` is the default; list the available names with
  `/v1/audio/voices`.
- `language`: `Auto`, `Chinese`, `English`, `Japanese`, `Korean`, `German`,
  `French`, `Russian`, `Portuguese`, `Spanish`, `Italian`.
- `instructions`: free-form style/emotion guidance, e.g.
  `"落ち着いた優しい声で"`.
- `response_format`: `wav`, `mp3`, `flac`, `pcm`, `opus`, `aac`.
- `speed`: 0.25-4.0.
- Streaming: `"stream": true` with `"response_format": "pcm"` (24kHz mono).

## LiteLLM

vLLM-Omni is an OpenAI-compatible upstream, so LiteLLM can expose it as an
`audio_speech` model:

```yaml
model_list:
  - model_name: qwen3-tts
    litellm_params:
      model: qwen3-tts
      custom_llm_provider: openai
      api_base: http://127.0.0.1:8002/v1
      api_key: os.environ/VLLM_API_KEY
    model_info:
      mode: audio_speech
```

The upstream `model` must be the served name (`qwen3-tts`), not the Hugging
Face repository ID; vLLM-Omni rejects any model name other than the one passed
to `--served-model-name`.

Call it through LiteLLM:

```sh
curl -sS http://127.0.0.1:4000/v1/audio/speech \
  -H "Authorization: Bearer ${LITELLM_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-tts","input":"こんにちは","voice":"vivian","language":"Japanese"}' \
  --output /tmp/via-litellm.wav
```

The OpenAI SDK can carry the vLLM-Omni extensions (`language`, `instructions`)
through `extra_body`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:4000/v1", api_key="...")
response = client.audio.speech.create(
    model="qwen3-tts",
    voice="vivian",
    input="今日は良い天気ですね。",
    extra_body={"language": "Japanese", "instructions": "落ち着いた声で"},
)
response.stream_to_file("out.wav")
```

Use a LiteLLM release from after November 2026: earlier builds ignored
`custom_llm_provider` on the audio routes.

## Configuration rationale

| Flag / env | Default | Rationale |
| --- | --- | --- |
| `VLLM_API_KEY` | — | vLLM reads it from the environment; `run` exits if unset. It is never passed on the command line |
| `LLM_SERV_HOST` / `LLM_SERV_PORT` | `0.0.0.0:8002` | Uses 8002 to avoid the default 8000; change it when another instance holds the port |
| `CUDA_VISIBLE_DEVICES` | `0` | Pins the 3090 when the host has more than one GPU |
| `LLM_MODEL_PATH` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | Path below `/opt/llm-serv/models`; the model is loaded locally, not from the network |
| `LLM_SERVED_MODEL_NAME` | `qwen3-tts` | Decouples the API name from the on-disk path |
| `LLM_STAGE_OVERRIDES` | both stages `enforce_eager: false` | Keeps CUDA graphs, torch.compile and the JIT kernel warmup on both stages; graphs are where the per-frame cost is won. Only override it to run eager while debugging |
| `--omni` | on | Selects the vLLM-Omni pipeline; stock `vllm serve` does not load the two-stage deploy config |
| `--trust-remote-code` | on | Qwen3-TTS ships its model code in the checkpoint |
| `HF_HOME` | `/opt/llm-serv/models/hf` | Shared Hugging Face cache for metadata and any remote-code dependencies |

## Operational notes

- **Logs.** `/var/log/llm-serv/qwen3-tts-{stdout,stderr}.log`. The journal only
  records start/stop events.
- **Restart.** `sudo systemctl restart llm-serv@qwen3-tts`. The model is
  reloaded and the pipeline warms up again.
- **One checkpoint per process.** CustomVoice, VoiceDesign and Base are
  separate checkpoints. To add voice cloning, download the Base checkpoint and
  start a second instance (or change `LLM_MODEL_PATH` and restart).
- **Memory.** The service uses about 8GB of VRAM, of which 0.35GB is CUDA-graph
  memory. Check `nvidia-smi` after the first request to confirm the expected
  footprint.
- **First start.** Model load, compile, kernel warmup and graph capture take
  several minutes. There is no start timeout; follow the stderr log until the
  listen line appears.
- **Throughput.** Expect about 0.012s of wall time per 83ms codec frame. If the
  stderr log says `Enforce eager set, disabling torch.compile, CUDAGraphs, and
  JIT kernel warmup`, an `enforce_eager` override reached the env file and the
  default is not in effect.
- **Model updates.** Download the new revision alongside the old one, change
  `LLM_MODEL_PATH` in `run` or the env file, and restart. Keep the previous
  directory until the new one is confirmed.
- **API key.** The server reads `VLLM_API_KEY` from the environment; `/health`
  remains public, while `/v1/*` requires the bearer token.

## Sources

- Engine: <https://github.com/vllm-project/vllm-omni> `v0.34.0`
- Installation and release pair: <https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/>
- Speech API: <https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/speech_api/>
- Recipe: <https://recipes.vllm.ai/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice>
- Model: <https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice>
  revision `0c0e3051`
