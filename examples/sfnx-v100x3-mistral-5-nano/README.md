# sFNX (V100 ×3) — Mistral 5 Nano UD-Q4_K_XL

[sFNX](https://github.com/johnfink8/sfnx) is a CUDA inference engine that splits **every layer** of the model
across three PCIe V100 cards (no NVLink needed). This example serves Mistral 5 Nano
(`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, GGUF architecture `nemochonk`) at Unsloth's
**UD-Q4_K_XL** quant: dense matrices Q8_0, experts MXFP4, with its Q8_0 MTP draft block and Pixtral
`mmproj-F16` picture encoder. The serving front end is a fork of Strata's `serve` (web UI,
OpenAI/Anthropic/Responses APIs, tools, pictures).

Validated on a 3× V100-32GB host (PCIe, no NVLink).

## Assumptions

| Item | Value |
| --- | --- |
| GPU | 3x V100-32GB, **every pair a CUDA peer** (`nvidia-smi topo -p2p r` → OK), not in a translated IOMMU domain |
| CUDA | Toolkit 12.9, paired with g++ 14; CUDA 13 drops `sm_70` and cannot build this |
| Compiler | g++ 14 (install it on distributions that do not ship it, or add `g++-14`/`gcc-14` symlinks), `cmake`, `ninja-build` |
| Model | Unsloth `NemoChonk-Nano-95B-A7B-Preview-GGUF`: **UD-Q4_K_XL** (2 shards, 53.4 GB), `mmproj-F16.gguf` (3.3 GB), `mtp-...-Q8_0.gguf` (3.5 GB), under `models/NemoChonk-Nano-95B-A7B/` |
| Runtime | `make FNX_MODEL=nano` → `bin/sfnx`, `bin/sfnx-vision`, `bin/fnx_run`; front venv (Python ≥3.14); llama.cpp @ `a37cc46` as `llama.cpp/`, llama.cpp @ `3ea58b12` as `llama.cpp-nano/` |

## Building

```sh
git clone https://github.com/johnfink8/sfnx.git && cd sfnx
git checkout 220a580                     # Mistral 5 Nano build and its current optimizations
# engine headers at the pinned llama.cpp
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
git -C llama.cpp checkout a37cc46
# Nano's picture encoder and reference tools link llama.cpp-nano
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-nano
git -C llama.cpp-nano checkout 3ea58b12
curl -LsSf https://astral.sh/uv/install.sh | sh        # for the front venv and hf downloads
uv python install 3.14
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python .
make FNX_MODEL=nano -j$(nproc)           # bin/sfnx, bin/sfnx-vision, bin/fnx_run
```

`models` must resolve to the directory **containing** `NemoChonk-Nano-95B-A7B/` (the config's paths are
relative to the checkout). Populate it with the Unsloth files:

```sh
uvx hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF \
  UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf \
  mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  mmproj-F16.gguf \
  --local-dir /opt/llm-serv/models/sfnx-nano/NemoChonk-Nano-95B-A7B
ln -s /opt/llm-serv/models/sfnx-nano models
```

Keep the model store on the fastest disk available (the engine reads weights from it while decoding).
The engine checks the cards, IOMMU domains, BAR1 sizes and every card-to-card peer link at startup.

## Running inside llm-serv

This directory is the `llm-serv` instance template (`run`, `env.example`, plus `bench.py` and
`stress.py` for measurements):

- `/opt/llm-serv/mistral-5-nano/run` ← this `run`
- `/etc/llm-serv/mistral-5-nano.env` ← `env.example`; for the standard layout this differs from
  the example only in `STRATA_API_KEY`. Host/port, engine path/config, model name and the READY
  wait are `run` defaults.
- `systemctl enable --now llm-serv@mistral-5-nano` — the checkout lives at `${SFNX_HOME}`
  (default `${INSTANCE_DIR}/engine`, i.e. `/opt/llm-serv/mistral-5-nano/engine`), must be
  owned by the service account, and its `models/` link points into the shared model store.
- The engine config is `serve/sfnx-nano.json`: 1,048,576-token context, six lanes, split
  K/V and Pixtral encoder, 64 GiB conversation cache, drafts from the MTP GGUF.

`run` starts the front server in the foreground (so `llm-serv@` manages it), reading the API key from
the env file. The API-exposed model name comes from `MODEL_NAME` (default `mistral-5-nano`; `run`
merges it into a per-instance copy of the engine config at start). The unit template already raises
`LimitMEMLOCK=infinity`, which sFNX needs for its host-side tables.

## Limits / operational notes

- One engine at a time: VRAM is full at idle; nothing else may open a CUDA context while it serves.
- The default config's conversation cache asks for 64 GiB of host RAM; size it down if the host
  cannot spare it.
- `STRATA_ENGINE_READY_S=0` makes the front wait for the engine's READY line as long as it takes
  (default 900 s; the template unit has no start timeout).
- Prompts are read one at a time; other lanes keep decoding between a read's chunks (and during a
  prompt pass with `FNX_NANO_MIX=1`). Six lanes.
- Nano always thinks; the front's thinking budget splits a request into two engine calls.

## Benchmarks (upstream reference)

`sFNX`'s own measurements on its 3× V100-32GB reference box, `serve/sfnx-nano.json`:

| Workload | 3 cards |
| --- | --- |
| Code edit, greedy | 548–563 tok/s |
| New code, greedy | 251–260 tok/s |
| Prose, the model's sampling | 181–198 tok/s |
| Six conversations decoding at once | 563 tok/s combined |
| Prompt reading 8k / 32k / 64k / 114k / 131k tokens | 6,584 / 6,202 / 5,929 / 5,531 / 5,413 tok/s |

See sFNX's `docs/benchmarks.md` and `docs/verification.md` for the method and exactness checks.
