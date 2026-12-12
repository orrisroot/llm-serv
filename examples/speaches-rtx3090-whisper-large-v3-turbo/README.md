# Speaches / RTX 3090 / Whisper large-v3-turbo

Serves OpenAI-compatible speech-to-text on a single RTX 3090 through
[Speaches](https://github.com/speaches-ai/speaches) (faster-whisper /
CTranslate2) with `deepdml/faster-whisper-large-v3-turbo-ct2`. This is a
standalone STT instance; it is independent of the LLM instances and listens on
its own port.

Whisper large-v3-turbo is the 809M-parameter distilled variant of large-v3:
99 languages including Japanese, MIT-licensed, and roughly twice as fast as
large-v3 at comparable accuracy. At INT8 on the 3090 the model occupies only a
few GB of VRAM, so it can share the host with other services.

## Target environment

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3090 24GB (Ampere / sm_86) |
| CUDA | CUDA 12 runtime libraries inside the venv (`nvidia-cuda-runtime-cu12`, `nvidia-cublas-cu12`, `nvidia-cudnn-cu12`, `nvidia-cufft-cu12`, `nvidia-curand-cu12`); the host only needs a driver new enough for the card. A CUDA 13 toolkit can stay installed, because CTranslate2 4.5 and the ONNX VAD use the CUDA 12 wheels from the venv |
| Engine | Speaches `v0.9.0-rc.3` (`24f209c9`), faster-whisper `1.1.1`, CTranslate2 `4.5.0` |
| Runtime | Python 3.12 venv at `<instance>/.venv`, built with `uv` |
| Model | `deepdml/faster-whisper-large-v3-turbo-ct2` (`4df90f75`, ~1.6GB on disk) |
| VRAM | ~2-3GB at `int8_float16` |
| Disk | ~5GB for the venv (including the CUDA 12 wheels) + ~1.6GB for the model |
| Listen address | `0.0.0.0:8001` (API key required) |

## Why Speaches (and why this model)

### Speaches gives an OpenAI-compatible STT endpoint

Speaches exposes the parts of the OpenAI audio API that an application
actually uses:

- `POST /v1/audio/transcriptions`
- `GET /v1/models`
- `GET /health`
- streaming transcription and a Realtime API for live input

The STT path is faster-whisper on CTranslate2, not vLLM and not a PyTorch
Whisper model. The venv still installs PyTorch for Speaches' optional
diarization stack, but transcription does not load it. The actual STT runtime
stays small, the model load is fast, and the VRAM footprint is low enough to
run beside the existing LLM services.

### large-v3-turbo is the right size for one 3090

The model is a distilled large-v3 with 809M parameters. It keeps the
99-language coverage and the Japanese accuracy of the Whisper family while
running roughly twice as fast as large-v3. On a 3090 the INT8 path is well
below real time, and the model fits in a few GB, so the rest of the 24GB card
stays available.

The checkpoint used here is the CTranslate2 conversion, not the PyTorch
original; `faster-whisper` loads it directly. Pin the revision so a later
upload cannot change the weights under a running service.

## Prerequisites

- The host is provisioned with the repo's service account, directories and
  template unit. See [Provisioning the host](../../README.md#provisioning-the-host),
  or follow [`docs/SETUP.md`](../../docs/SETUP.md) for the whole procedure in
  order.
- `ffmpeg` for decoding mp3/m4a and other compressed inputs:

  ```sh
  sudo apt-get install -y ffmpeg       # Debian / Ubuntu
  # or: sudo dnf install -y ffmpeg-free # Fedora / RHEL / Rocky with EPEL
  ```

- `uv` for the account that builds the runtime. See
  [Tooling](../../README.md#tooling).
- A driver that exposes the 3090; check with `nvidia-smi`.

The instance name is `whisper` throughout this document.

## Layout

Instance names are model names, so the instance directory is the unit of
deletion, backup and rebuild. The engine source sits inside it:

```text
/opt/llm-serv/whisper/
  run
  .venv/
  speaches/              # source checkout; build-time only
  realtime-console/
  model_aliases.json
```

`run` does not reference `speaches/`; the checkout is kept for reproducible
rebuilds. The other examples use the same split: build-only source lives with
the instance or under a pinned `/opt/llm-serv/<engine>` tree, while the runtime
artifacts stay in `.venv/` or `bin/`.

## Building the runtime

Speaches is not published as a PyPI wheel; it is built from its source checkout
with its locked dependency set. Its `uv.lock` requires uv `~=0.8.14`, so the
commands below run that uv version through `uvx` instead of changing the uv
installed for the account.

### Source checkout

The instance directory exists first; the checkout is created inside it:

```sh
sudo install -d -m 0755 -o root -g root /opt/llm-serv/whisper
sudo install -d -o "$USER" -g "$(id -gn)" /opt/llm-serv/whisper/speaches
git clone --branch v0.9.0-rc.3 --depth 1 \
  https://github.com/speaches-ai/speaches.git /opt/llm-serv/whisper/speaches
```

### Python and virtualenv

The venv is created at its final path, because a venv bakes absolute paths into
its scripts. The interpreter itself is installed under `/opt/llm-serv/python`
so the `llm-serv` account can read it.

```sh
# Run uv from the instance directory (no pyproject.toml): Speaches' project
# pins uv 0.8.14, and `uv venv` enforces that pin when it sees the project file.
cd /opt/llm-serv/whisper

sudo env "PATH=$PATH" UV_PYTHON_INSTALL_DIR=/opt/llm-serv/python \
  uv python install 3.12
sudo env "PATH=$PATH" UV_PYTHON_INSTALL_DIR=/opt/llm-serv/python \
  uv venv --python 3.12 /opt/llm-serv/whisper/.venv

# Make the venv writable by you for the install.
sudo chown -R "$USER" /opt/llm-serv/whisper/.venv
```

### Dependencies and Speaches

```sh
cd /opt/llm-serv/whisper/speaches

# Install the locked runtime dependencies, but not the project itself.
UV_PROJECT_ENVIRONMENT=/opt/llm-serv/whisper/.venv \
  uvx --from uv==0.8.14 uv sync --frozen --no-dev --no-install-project

# Install Speaches as a normal package (not editable), so the service does
# not import from the source checkout at runtime.
uvx --from uv==0.8.14 uv pip install \
  --python /opt/llm-serv/whisper/.venv/bin/python \
  --no-deps .
```

CTranslate2 4.5 needs CUDA 12 cuBLAS and cuDNN 9. The host may have a newer
toolkit, so install the matching wheels into the venv:

```sh
uvx --from uv==0.8.14 uv pip install \
  --python /opt/llm-serv/whisper/.venv/bin/python \
  'nvidia-cuda-runtime-cu12==12.*' \
  'nvidia-cublas-cu12==12.*' \
  'nvidia-cudnn-cu12==9.*' \
  'nvidia-cufft-cu12==11.*' \
  'nvidia-curand-cu12==10.*'
```

`run` prepends those `nvidia/*/lib` directories to `LD_LIBRARY_PATH`, so the
CUDA 12 libraries win over a CUDA 13 toolkit installed under
`/usr/local/cuda`.

Validate as the service account, from outside the source checkout. The venv's
CUDA libraries have to be on the loader path, as they are in `run`:

```sh
cd /tmp
NV_LIBS="$(find /opt/llm-serv/whisper/.venv/lib/python3.12/site-packages/nvidia \
  -maxdepth 3 -type d -name lib | paste -sd:)"

sudo -u llm-serv env LD_LIBRARY_PATH="${NV_LIBS}" \
  /opt/llm-serv/whisper/.venv/bin/python - <<'PY'
import faster_whisper, ctranslate2, speaches
print("speaches", speaches.__file__)
print("faster-whisper", faster_whisper.__version__)
print("ctranslate2", ctranslate2.__version__)
PY
```

Then restore ownership:

```sh
sudo chown -R root:llm-serv /opt/llm-serv/whisper/.venv
sudo chown -R root:root /opt/llm-serv/whisper/speaches
sudo chown -R root:root /opt/llm-serv/python
```

### Static runtime files

Speaches resolves two files relative to the working directory: the static
Realtime console and `model_aliases.json`. Both must sit next to the instance,
or the API starts and then fails on the first request.

```sh
sudo install -d -m 0755 -o root -g root /opt/llm-serv/whisper/realtime-console
sudo cp -a /opt/llm-serv/whisper/speaches/realtime-console/. \
  /opt/llm-serv/whisper/realtime-console/
sudo install -m 0644 /opt/llm-serv/whisper/speaches/model_aliases.json \
  /opt/llm-serv/whisper/model_aliases.json
sudo chown -R root:root /opt/llm-serv/whisper/realtime-console \
  /opt/llm-serv/whisper/model_aliases.json
```

## Model files

Speaches uses the Hugging Face cache directly. Keep the cache in the shared
model store and make it group-writable so the service can create lock files and
metadata:

```sh
sudo install -d -m 0775 -o root -g llm-serv /opt/llm-serv/models/hf
sudo install -d -m 0775 -o root -g llm-serv /opt/llm-serv/models/hf/hub

sudo env "PATH=$PATH" HF_HOME=/opt/llm-serv/models/hf \
  uvx hf download deepdml/faster-whisper-large-v3-turbo-ct2 \
  --revision 4df90f75321148c3a29a9e2351b7ddf8f5b115a8
```

The download is about 1.6GB. Confirm the service account can read the weights
and can write cache metadata (the `refs` file is updated on model load):

```sh
sudo chgrp -R llm-serv /opt/llm-serv/models/hf
sudo chmod -R g+w /opt/llm-serv/models/hf

sudo -u llm-serv find \
  /opt/llm-serv/models/hf/hub/models--deepdml--faster-whisper-large-v3-turbo-ct2 \
  -name model.bin -readable -print
```

The service does not download models at startup. If the cache is empty, the
first transcription request returns `404 Model ... is not installed locally`.

## Installation

### Scripts

```sh
cd examples/speaches-rtx3090-whisper-large-v3-turbo

sudo install -o root -g llm-serv -m 0750 run         /opt/llm-serv/whisper/run
sudo install -o root -g llm-serv -m 0640 env.example /etc/llm-serv/whisper.env
sudoedit /etc/llm-serv/whisper.env   # replace the placeholder with the real key
```

The deployed env file normally differs from `env.example` only in
`SPEACHES_API_KEY`; host/port, GPU, compute type and TTL are `run` defaults.

### Start

```sh
sudo systemctl enable --now llm-serv@whisper
```

Startup is quick because the model is not loaded until the first request.
Watch it with:

```sh
sudo tail -f /var/log/llm-serv/whisper-stderr.log
```

The first transcription loads the model; later requests reuse it because
`STT_MODEL_TTL=-1`.

## Verification

```sh
source <(sudo cat /etc/llm-serv/whisper.env)

curl -sf http://127.0.0.1:8001/health

curl -s http://127.0.0.1:8001/v1/models \
  -H "Authorization: Bearer ${SPEACHES_API_KEY}"

curl -s http://127.0.0.1:8001/v1/audio/transcriptions \
  -H "Authorization: Bearer ${SPEACHES_API_KEY}" \
  -F model=deepdml/faster-whisper-large-v3-turbo-ct2 \
  -F file=@sample.wav \
  -F language=ja \
  -F response_format=verbose_json
```

The first request after a start takes a few seconds while the model loads; a
warm request is well under real time. For a rough measurement, run a known
60-second clip through `time curl ...` and compare the wall time to 60 seconds.

## Configuration rationale

| Flag / env | Default | Rationale |
| --- | --- | --- |
| `SPEACHES_API_KEY` → `API_KEY` | — | `run` maps the user-facing name to Speaches' config field and exits if unset. `/health`, `/docs` and `/openapi.json` stay public |
| `LLM_SERV_HOST` / `LLM_SERV_PORT` | `0.0.0.0:8001` | Keeps STT off the LLM's port 8000. Set `127.0.0.1` when a reverse proxy fronts it |
| `CUDA_VISIBLE_DEVICES` | `0` | Pins the 3090 when the host has more than one GPU |
| `LLM_WHISPER_DEVICE` → `WHISPER__INFERENCE_DEVICE` | `cuda` | CTranslate2 runs on the GPU |
| `LLM_WHISPER_COMPUTE_TYPE` → `WHISPER__COMPUTE_TYPE` | `int8_float16` | Fastest practical path on Ampere and the smallest footprint; use `float16` if accuracy matters more than VRAM |
| `WHISPER__DEVICE_INDEX` | `0` | First visible device after `CUDA_VISIBLE_DEVICES` |
| `LLM_WHISPER_NUM_WORKERS` → `WHISPER__NUM_WORKERS` | `1` | One worker is enough for a single 3090; raise only after measuring |
| `LLM_STT_MODEL_TTL` → `STT_MODEL_TTL` | `-1` | Keep the model resident; the built-in default unloads after 5 idle minutes |
| `ENABLE_UI` | `false` | Disables the Gradio UI; the service is API-only |
| `HF_HOME` | `/opt/llm-serv/models/hf` | Shared Hugging Face cache in the model store |
| `LOG_LEVEL` | `info` | Avoids the debug-level request and config chatter |

## LiteLLM

Speaches is an OpenAI-compatible upstream, so LiteLLM can expose it as an
`audio_transcription` model. The LiteLLM model name can be simpler than the
upstream repository ID:

```yaml
model_list:
  - model_name: whisper
    litellm_params:
      model: deepdml/faster-whisper-large-v3-turbo-ct2
      custom_llm_provider: openai
      api_base: http://127.0.0.1:8001/v1
      api_key: os.environ/SPEACHES_API_KEY
    model_info:
      mode: audio_transcription
```

Then call LiteLLM with `model=whisper`:

```sh
curl -s http://127.0.0.1:4000/v1/audio/transcriptions \
  -H "Authorization: Bearer ${LITELLM_API_KEY}" \
  -F model=whisper \
  -F file=@sample.wav \
  -F language=ja
```

Use a LiteLLM release from after November 2026: earlier builds ignored
`custom_llm_provider` on the audio routes.

## Operational notes

- **Logs.** `/var/log/llm-serv/whisper-{stdout,stderr}.log`. The journal only
  records start/stop events.
- **Restart.** `sudo systemctl restart llm-serv@whisper`. The model is reloaded
  on the next request.
- **Multiple models.** Speaches can serve any CTranslate2 Whisper checkpoint
  present in the HF cache; the request's `model` field selects it. Download
  another checkpoint with `uvx hf download` and use its repository ID. The
  `MODEL_ID` in `run` is only the startup cache warning.
- **Port and authentication.** The service binds `0.0.0.0:8001` by default.
  Set `LLM_SERV_HOST=127.0.0.1` to keep it on loopback, or `LLM_SERV_PORT=` to
  move it.
- **GPU sharing.** At ~2-3GB the service can share the 3090 with another small
  service, but check `nvidia-smi` after the first request. The 3090 is not
  partitioned; a large LLM on the same card will compete for VRAM.
- **Private /tmp.** The shared template sets `PrivateTmp=true`; temporary
  upload and decode files stay inside the service's private `/tmp`.
- **No model download at startup.** This is deliberate: a missing or gated
  checkpoint fails the first request with a clear 404 instead of blocking
  service startup. Pre-download and pin the revision as above.
- **Startup fails with `Directory 'realtime-console/dist' does not exist`.**
  The static console was not copied. Run the `cp -a` step under
  [Static runtime files](#static-runtime-files) and restart.
- **Transcription returns 500 with `FileNotFoundError: model_aliases.json`.**
  Copy `model_aliases.json` next to the instance, as shown under
  [Static runtime files](#static-runtime-files), and restart.

## Sources

- Engine: <https://github.com/speaches-ai/speaches> `v0.9.0-rc.3`
- faster-whisper: <https://github.com/SYSTRAN/faster-whisper>
- Model: <https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2>
  revision `4df90f75`
- RTX 3090 STT reference measurements: <https://oinf.org/gpus/rtx-3090>
