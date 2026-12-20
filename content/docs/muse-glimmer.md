+++
title = "Muse Glimmer 1.5"
description = "Serve Meta’s 30B model on four Blackhole chips with SGLang-TorchTPU, torch_tpu 0.3 and libtt. Try text, images and video through the OpenAI-compatible chat API."
weight = 37
+++

This experimental recipe uses the [Glimmer branch of SGLang-TorchTPU](https://github.com/relativity-project/sglang-torchtpu/tree/40e6de965b94339d583d45af9cf905c8cd342d04) and [libtt built from source](https://github.com/pcmoritz/libtt/commit/94492ddcf298fb518c85242bd896abe1b8144652). Start with a fresh checkout and environment. The [Qwen guide](@/docs/pytorch-sglang.md) uses different versions.

## Prepare the host

Use an x86-64 Linux host with four connected Blackhole chips, such as a QuietBox 2. Follow [Getting started](@/docs/getting-started.md#install-the-system-software) to install the driver and verify that `tt-smi` sees all four chips. Stop any server using them. You'll need Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Bazelisk](https://github.com/bazelbuild/bazelisk). Make Bazelisk available on your path as `bazel`.

Allow about 60 GB for the [BF16 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) plus space for the [libtt build](@/docs/software-stack.md#build-and-test-libtt), Python environment and compilation caches.

## Build libtt

Run these commands in a new working directory. The build uses the Bazel version pinned in the repository.

```sh
git clone https://github.com/pcmoritz/libtt.git
(
  cd libtt
  git checkout 94492ddcf298fb518c85242bd896abe1b8144652
  bazel build -c opt //:jax_tt_plugin_wheel
)
```

## Install SGLang-TorchTPU

Clone the serving code alongside `libtt`. The TPU dependency file pins `torch_tpu==0.3.0` and JAX. Install the CPU builds of the PyTorch packages first, then let uv resolve the remaining dependencies from PyPI.

```sh
git clone --branch codex/glimmer-15-torch-tpu-03 \
  https://github.com/relativity-project/sglang-torchtpu.git
cd sglang-torchtpu
git checkout 40e6de965b94339d583d45af9cf905c8cd342d04
uv venv -p 3.12 .venv
uv pip install --python .venv/bin/python --no-deps \
  --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.13.0+cpu' 'torchvision==0.28.0+cpu' \
  'torchaudio==2.11.0+cpu' 'torchao==0.9.0+cpu'
cp python/pyproject_tpu.toml python/pyproject.toml
SGLANG_BUILD_RUST_EXTS=none uv pip install --python .venv/bin/python \
  --no-sources -e python/
git restore -- python/pyproject.toml
uv pip install --python .venv/bin/python --no-deps -e .
uv pip install --python .venv/bin/python --no-deps ../libtt/bazel-bin/jax_tt_plugin-*.whl
uv pip check --python .venv/bin/python
```

Use the wheel from the build above. It shares a version number with an older PyPI release. The editable installs use the checkout directly, so keep it in place.

## Download and launch

Run the rest of the commands from `sglang-torchtpu`. Download the full checkpoint, including the processor, tokenizer and chat template. Read the [model license](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/LICENSE) before use.

```sh
.venv/bin/hf download meta-models/Muse-Glimmer-1.5-30B \
  --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa \
  --local-dir "$HOME/models/muse-glimmer-1.5-30b"
```

Clear any single-chip settings from earlier examples. This command binds the server to localhost and uses the downloaded files offline.

```sh
unset TT_VISIBLE_DEVICES TT_MESH_GRAPH_DESC_PATH TPU_LIBRARY_PATH
MODEL="$HOME/models/muse-glimmer-1.5-30b" HOST=127.0.0.1 PORT=30000 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python -m benchmark.tpu.launch_server \
  --config recipe/configs/muse_glimmer_15/blackhole.py
```

On a four-chip QuietBox 2, the first launch took about **nine minutes** from starting the command to a successful health check, with the checkpoint downloaded locally and empty compilation caches. Restarting with cached kernels took about three minutes. The server loads the weights and compiles the decoder for several input lengths and batch sizes.

Leave the server running. In a second terminal, change to the same checkout and wait for a successful health check. Connection failures and HTTP 503 are expected during warmup. The model can appear in the list before it is ready. If the wait times out, check the server log.

```sh
curl -fsS --retry 180 --retry-delay 10 --retry-connrefused \
  --max-time 15 http://127.0.0.1:30000/health && \
  curl -fsS http://127.0.0.1:30000/v1/models
```

Look for `muse-glimmer-1.5` in the response. You can ignore the startup warning about `/v1/responses` being disabled. This build uses the Chat Completions endpoint.

## Send a text prompt

```sh
curl -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5",
    "messages": [{"role": "user", "content": "What is the capital of France? Reply with just the city name."}],
    "reasoning_effort": "low",
    "temperature": 0,
    "max_tokens": 512
  }'
```

Look for Paris in `choices[0].message.content`. Reasoning uses part of the output budget. If the response ends with `finish_reason` set to `length` before the final answer, increase `max_tokens` or shorten the input.

## Try images and video

The [example client](https://github.com/relativity-project/sglang-torchtpu/blob/40e6de965b94339d583d45af9cf905c8cd342d04/benchmark/tpu/recipe/configs/muse_glimmer_15/chat.py) generates a blue clip and a red still in memory. It asks for their colors in order. You should get **blue, then red**.

```sh
.venv/bin/python benchmark/tpu/recipe/configs/muse_glimmer_15/chat.py
```

To try your own files, replace the paths below. You can pass either flag alone or combine them.

```sh
.venv/bin/python benchmark/tpu/recipe/configs/muse_glimmer_15/chat.py \
  --video clip.mp4 --image still.png \
  --prompt "Describe the video in order, then describe the still image separately."
```

The first request with a new media size can take longer while kernels compile. The client reads a PNG or JPEG and a short MP4 on the client machine. It sends each file as a base64 data URL in a separate `image_url` or `video_url` content part. Server-side file access is disabled. Glimmer samples video frames and adds timestamps. This recipe ignores audio.

## Capacity and precision

The [four-chip configuration](https://github.com/relativity-project/sglang-torchtpu/blob/40e6de965b94339d583d45af9cf905c8cd342d04/benchmark/tpu/recipe/configs/muse_glimmer_15/blackhole.py) sets these limits.

| Setting | Value |
| --- | --- |
| Context per request | 10,240 tokens including media, timestamps, reasoning and answer |
| Shared KV cache | 16,384 tokens across requests |
| Prefill | One request at a time, in chunks of up to 512 tokens |
| Decode | Up to four requests at once |
| Vision embedding cache | 256 MiB |

The server converts decoder MLP weights to FP8 at load time, with a scale per output channel. It keeps attention, vision, the KV cache and the output head in BF16. The original checkpoint stays in BF16 on disk.

Start with small images and short clips. If a request exceeds the context limit, shorten the clip, reduce the image resolution or leave fewer tokens for generation.

## Measure text throughput

To repeat the [models page benchmark](@/models/_index.md#how-we-measure), leave the server running with no other traffic. The [benchmark script](../../examples/serving_bench.py) uses Python's standard library and streams 128 tokens per request with greedy decoding.

```sh
curl -fLO https://relativity.cc/examples/serving_bench.py
python3 serving_bench.py single --url http://127.0.0.1:30000
python3 serving_bench.py batched --batches 4 --url http://127.0.0.1:30000
```

On the same four-chip host, one request with the short prompt decoded at **37.1 tokens/s**. Four concurrent requests with the code prompt generated **128.0 tokens/s total**, including prefill, with a median decode rate of **34.1 tokens/s per request**.

These are warm text measurements. The single-request rate is the median of five runs after two warmups. The four-request figures are medians over three warmed batches. Image and video processing add work before the first token.

When you're done, press Ctrl+C in the server terminal to free the chips.
