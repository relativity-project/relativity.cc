+++
title = "Models"
description = "Qwen3, Qwen3.5 and Qwen3.8 models, dense, hybrid and mixture-of-experts, served with SGLang-JAX or SGLang-TorchTPU and libtt on Blackhole, with performance numbers, speculative decoding, and known gaps."
template = "models.html"
+++

## Supported models

These models run on SGLang-JAX's TT backend and libtt. Matmul weights, including the LM head, are stored in BFP8, Tenstorrent's 8-bit block floating point format, in which each group of 16 values shares an exponent. The mixture-of-experts models' experts are the exception: TTNN's fused MoE kernel stores them in BFP4, with 4 bits per value. Everything else (embeddings, norm weights, activations and the KV cache) is BF16. All of them but Qwen3.8-Flash-Next also run on [SGLang-TorchTPU](#sglang-torchtpu), SGLang's PyTorch server, with FP8 weights.

<p class="perf-key"><span class="perf-key-decode">decode</span> tokens per second after the first token, for a single greedy request without speculative decoding, higher is better<br><span class="perf-key-sampled">sampled</span> the same request sampled at temperature 0.7, without top-p or top-k (see <a href="#sampling">Sampling</a>)<br><span class="perf-key-ttft">first token</span> milliseconds to the first token of a 215-token prompt, lower is better</p>

<table class="perf-table">
<thead><tr><th scope="col">Model</th><th scope="col">Metric</th><th scope="col">1 chip</th><th scope="col">2 chips</th><th scope="col">4 chips</th></tr></thead>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3-8B">Qwen3-8B</a><span class="perf-arch">dense</span></th><td class="perf-metric">decode</td><td>47.0</td><td>81.0</td><td>124.4</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td>45.2</td><td>75.1</td><td>110.9</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td>113</td><td>76</td><td>54</td></tr>
</tbody>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3-14B">Qwen3-14B</a><span class="perf-arch">dense</span></th><td class="perf-metric">decode</td><td>27.0</td><td>49.4</td><td>83.3</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td>26.4</td><td>47.2</td><td>77.2</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td>179</td><td>110</td><td>76</td></tr>
</tbody>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3-32B">Qwen3-32B</a><span class="perf-arch">dense</span></th><td class="perf-metric">decode</td><td class="perf-none">—</td><td>22.7</td><td>40.6</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td class="perf-none">—</td><td>22.2</td><td>39.0</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td class="perf-none">—</td><td>229</td><td>147</td></tr>
</tbody>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3.5-9B">Qwen3.5-9B</a><span class="perf-arch">hybrid</span></th><td class="perf-metric">decode</td><td>43.5</td><td>74.7</td><td>117.0</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td>41.1</td><td>66.7</td><td>98.3</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td>159</td><td>108</td><td>78</td></tr>
</tbody>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3.8-27B">Qwen3.8-27B</a><span class="perf-arch">hybrid</span></th><td class="perf-metric">decode</td><td class="perf-none">—</td><td>26.7</td><td>46.1</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td class="perf-none">—</td><td>25.6</td><td>42.8</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td class="perf-none">—</td><td>271</td><td>179</td></tr>
</tbody>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3-30B-A3B">Qwen3-30B-A3B</a><span class="perf-arch">MoE</span></th><td class="perf-metric">decode</td><td class="perf-none">—</td><td>104.3</td><td>127.4</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td class="perf-none">—</td><td>95.0</td><td>113.5</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td class="perf-none">—</td><td>97</td><td>69</td></tr>
</tbody>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3.5-35B-A3B">Qwen3.5-35B-A3B</a><span class="perf-arch">MoE</span></th><td class="perf-metric">decode</td><td class="perf-none">—</td><td>88.9</td><td>109.2</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td class="perf-none">—</td><td>78.2</td><td>92.5</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td class="perf-none">—</td><td>141</td><td>104</td></tr>
</tbody>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3.8-Flash-Next">Qwen3.8-Flash-Next</a><span class="perf-arch">MoE</span></th><td class="perf-metric">decode</td><td class="perf-none">—</td><td class="perf-none">—</td><td>42.7</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td class="perf-none">—</td><td class="perf-none">—</td><td>39.4</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td class="perf-none">—</td><td class="perf-none">—</td><td>810</td></tr>
</tbody>
</table>

A dash means the model doesn't fit on one chip or we haven't run that configuration yet. Dense models use full attention in every layer; the hybrid models (Qwen3.5, Qwen3.8) mix gated DeltaNet layers with full attention. The mixture-of-experts (MoE) models run each token through a few of their experts, with the experts split over the chips. Qwen3-30B-A3B and Qwen3.5-35B-A3B use 8 of 128 and 256 experts, about 3B active parameters, and need at least two chips; Qwen3.8-Flash-Next uses 10 of 512 and needs four. Qwen3.5-35B-A3B and Qwen3.8-Flash-Next are also hybrid.

Measured on a [QuietBox 2](../hardware/#quietbox-2) with libtt 0.2.2 and SGLang-JAX `6282ec6`, using the [inference recipe](@/docs/inference.md) with `--tp-size` set to the chip count, overlap scheduling on (remove `--disable-overlap-schedule` from the launch command) and `JAX_DEFAULT_PRNG_IMPL=unsafe_rbg` (see [Sampling](#sampling)). Each number decodes 128 tokens, one request at a time and without [speculative decoding](#speculative-decoding), taking the median of five runs after two warmups. [How we measure](#how-we-measure) has the prompts, the timing and a script that takes the same measurements.

## Sampling

Set `JAX_DEFAULT_PRNG_IMPL=unsafe_rbg` in the launch command's environment when requests sample:

```sh
export JAX_DEFAULT_PRNG_IMPL=unsafe_rbg
```

It makes JAX draw its random bits with libtt's native generator. JAX's default Threefry generator adds about 18 ms to every sampled token on Blackhole for the Qwen3 models' 151,936-token vocabulary, and 29 ms for Qwen3.8-Flash-Next's 248,320. That slows sampled decode on one chip from 45.2 to about 25 tokens per second for Qwen3-8B.

With it, sampling at temperature 0.7 adds 0.8 to 1.0 ms per token for the Qwen3 models and 1.3 to 2.0 ms for Qwen3.5 and Qwen3.8, whose vocabulary is larger. Its share grows as decode gets faster: from 2% for Qwen3-32B on two chips to 16% for Qwen3.5-9B on four. `top_p` and `top_k` each add a search over the vocabulary to every step, and a request that sets only `temperature` runs neither. Qwen3-8B, one request, tokens per second:

| Sampling parameters | 1 chip | 4 chips |
| --- | ---: | ---: |
| greedy (`temperature: 0`) | 47.0 | 124.4 |
| `temperature: 0.7` | 45.2 | 110.9 |
| `temperature: 0.7, top_p: 0.95` | 39.9 | 83.6 |
| `temperature: 0.7, top_k: 20` | 39.9 | 83.6 |
| `temperature: 0.7, top_p: 0.95, top_k: 20` | 35.6 | 66.8 |

In a batch, a search runs for every request as long as any request in the batch needs it. `min_p` filters without a search.

## Batched throughput

Decode throughput on four chips with several requests in flight. Each request sends a 19-token code prompt and generates 128 tokens. Total throughput includes the time the requests' prefills take, so it's lower than the number of requests times the per-user rate (see [How we measure](#how-we-measure)).

<p class="perf-key"><span class="perf-key-total">total</span> tokens per second across all requests, from sending them until the last one finishes, prefills included<br><span class="perf-key-decode">per user</span> each request's decode rate after its first token, the median over requests</p>

<table class="perf-table">
<thead><tr><th scope="col">Model</th><th scope="col">Metric</th><th scope="col">1 request</th><th scope="col">4 requests</th><th scope="col">8 requests</th><th scope="col">16 requests</th></tr></thead>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-8B">Qwen3-8B</a><span class="perf-arch">dense</span></th><td class="perf-metric">total</td><td>120</td><td>439</td><td>770</td><td>1139</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>123.1</td><td>117.3</td><td>105.6</td><td>82.6</td></tr>
</tbody>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-14B">Qwen3-14B</a><span class="perf-arch">dense</span></th><td class="perf-metric">total</td><td>81</td><td>302</td><td>541</td><td>902</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>82.6</td><td>79.3</td><td>73.0</td><td>64.0</td></tr>
</tbody>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-32B">Qwen3-32B</a><span class="perf-arch">dense</span></th><td class="perf-metric">total</td><td>39</td><td>148</td><td>274</td><td>444</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>40.3</td><td>39.0</td><td>37.3</td><td>32.6</td></tr>
</tbody>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3.5-9B">Qwen3.5-9B</a><span class="perf-arch">hybrid</span></th><td class="perf-metric">total</td><td>113</td><td>392</td><td>660</td><td>999</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>116.7</td><td>104.9</td><td>88.7</td><td>71.1</td></tr>
</tbody>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3.8-27B">Qwen3.8-27B</a><span class="perf-arch">hybrid</span></th><td class="perf-metric">total</td><td>45</td><td>160</td><td>284</td><td>448</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>46.0</td><td>42.1</td><td>38.0</td><td>30.9</td></tr>
</tbody>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-30B-A3B">Qwen3-30B-A3B</a><span class="perf-arch">MoE</span></th><td class="perf-metric">total</td><td>121</td><td>424</td><td>707</td><td>1014</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>125.8</td><td>114.8</td><td>96.9</td><td>73.8</td></tr>
</tbody>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3.5-35B-A3B">Qwen3.5-35B-A3B</a><span class="perf-arch">MoE</span></th><td class="perf-metric">total</td><td>104</td><td>342</td><td>566</td><td>820</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>108.6</td><td>92.2</td><td>77.3</td><td>58.2</td></tr>
</tbody>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3.8-Flash-Next">Qwen3.8-Flash-Next</a><span class="perf-arch">MoE</span></th><td class="perf-metric">total</td><td>39</td><td>100</td><td>145</td><td>170</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>42.2</td><td>27.9</td><td>21.3</td><td>11.6</td></tr>
</tbody>
</table>

To serve more requests at once, raise `--max-running-requests` and `--max-total-tokens` in the launch command (we used 16 and 4096). For Qwen3.5 and Qwen3.8, also set `--max-recurrent-state-size` to the same value as `--max-running-requests`; otherwise SGLang-JAX keeps a quarter of the recurrent state slots in reserve and runs at most 12 of 16 requests at once.

These batched numbers are greedy and also use overlap scheduling, with the same libtt and SGLang-JAX as above.

## SGLang-TorchTPU

[SGLang-TorchTPU](@/docs/pytorch-sglang.md), SGLang's PyTorch server for TPUs, also runs these models except Qwen3.8-Flash-Next, through torch_tpu and libtt. It's experimental. Here are the same measurements with FP8 weights: Qwen's FP8 checkpoints for Qwen3-8B, Qwen3-14B, Qwen3-32B, Qwen3.8-27B, Qwen3-30B-A3B and Qwen3.5-35B-A3B, and `--quantization fp8` for Qwen3.5-9B, which has no FP8 checkpoint. FP8 weights take about as many bytes as SGLang-JAX's BFP8 weights above; the mixture-of-experts models' FP8 experts take twice as many as its BFP4 experts.

<p class="perf-key"><span class="perf-key-decode">decode</span> tokens per second for a single greedy request, higher is better<br><span class="perf-key-sampled">sampled</span> the same request sampled at temperature 0.7, without top-p or top-k<br><span class="perf-key-ttft">first token</span> milliseconds to the first token of a 215-token prompt, lower is better</p>

<table class="perf-table">
<thead><tr><th scope="col">Model</th><th scope="col">Metric</th><th scope="col">1 chip</th><th scope="col">2 chips</th><th scope="col">4 chips</th></tr></thead>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3-8B-FP8">Qwen3-8B-FP8</a><span class="perf-arch">dense</span></th><td class="perf-metric">decode</td><td>44.3</td><td>74.1</td><td>115.0</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td>42.8</td><td>70.1</td><td>105.8</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td>204</td><td>141</td><td>107</td></tr>
</tbody>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3-14B-FP8">Qwen3-14B-FP8</a><span class="perf-arch">dense</span></th><td class="perf-metric">decode</td><td>25.8</td><td>46.7</td><td>76.2</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td>25.3</td><td>45.2</td><td>72.1</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td>316</td><td>197</td><td>147</td></tr>
</tbody>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3-32B-FP8">Qwen3-32B-FP8</a><span class="perf-arch">dense</span></th><td class="perf-metric">decode</td><td class="perf-none">—</td><td>22.5</td><td>38.5</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td class="perf-none">—</td><td>22.1</td><td>37.4</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td class="perf-none">—</td><td>387</td><td>268</td></tr>
</tbody>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3.5-9B">Qwen3.5-9B</a><span class="perf-arch">hybrid</span></th><td class="perf-metric">decode</td><td>37.1</td><td>58.5</td><td>85.6</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td>35.4</td><td>54.4</td><td>77.3</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td>331</td><td>220</td><td>163</td></tr>
</tbody>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3.8-27B-FP8">Qwen3.8-27B-FP8</a><span class="perf-arch">hybrid</span></th><td class="perf-metric">decode</td><td class="perf-none">—</td><td>25.2</td><td>42.2</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td class="perf-none">—</td><td>24.4</td><td>40.0</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td class="perf-none">—</td><td>535</td><td>375</td></tr>
</tbody>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8">Qwen3-30B-A3B-FP8</a><span class="perf-arch">MoE</span></th><td class="perf-metric">decode</td><td class="perf-none">—</td><td>84.6</td><td>104.1</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td class="perf-none">—</td><td>79.5</td><td>97.0</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td class="perf-none">—</td><td>165</td><td>128</td></tr>
</tbody>
<tbody>
<tr class="perf-decode"><th scope="rowgroup" rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8">Qwen3.5-35B-A3B-FP8</a><span class="perf-arch">MoE</span></th><td class="perf-metric">decode</td><td class="perf-none">—</td><td>71.6</td><td>88.4</td></tr>
<tr class="perf-sampled"><td class="perf-metric">sampled</td><td class="perf-none">—</td><td>65.6</td><td>79.2</td></tr>
<tr class="perf-ttft"><td class="perf-metric">first token</td><td class="perf-none">—</td><td>270</td><td>200</td></tr>
</tbody>
</table>

A dash means the model doesn't fit on one chip. Across these configurations, greedy decode reaches 73% to 99% of the [SGLang-JAX rates above](#supported-models). The first token takes 1.7 to 2.1 times as long. With [16 requests in flight](#batched-throughput-with-sglang-torchtpu), total throughput reaches 51% to 79% of the SGLang-JAX rates. The two servers use different weight formats and libtt revisions.

We measured on the same QuietBox 2 with [libtt `f7d91ba`](https://github.com/pcmoritz/libtt/commit/f7d91bae496203df3350d4510f2a38e8b7b357f1), [SGLang-TorchTPU `41c939c`](https://github.com/sgl-project/sglang-torchtpu/commit/41c939c9754c5bb56721c032f376cedc009e1b1c), torch_tpu 0.3.0 and PyTorch 2.13.0. The [MTP](#mtp) and [DFlash](#dflash) draft runs use [libtt `0f4d05f`](https://github.com/pcmoritz/libtt/commit/0f4d05f7eb1871b78e0bc74636da5c18d635c8e9) to fix a product reduction that fails during trace capture on `f7d91ba`.

To reproduce these builds, use the [installation steps](@/docs/pytorch-sglang.md#install) with the revisions here. Skip the override file, omit `--override overrides.txt`, set `SGLANG_BUILD_RUST_EXTS=none` for installation and use the [libtt wheel built from source](@/docs/software-stack.md#build-and-test-libtt). This SGLang-TorchTPU revision already pins torch_tpu 0.3.0.

We used the [FP8 launch command](@/docs/pytorch-sglang.md#fp8-weights) with `--tp-size` set to the chip count, `--mem-fraction-static 0.85 --max-running-requests 2 --tpu-compile-tokens 64 256 --chunked-prefill-size 256 --disable-radix-cache`. Each request generated 128 tokens. We report the median of five runs after two warmups.

- For [hybrid models](@/docs/pytorch-sglang.md#hybrid-models), we added `--no-enable-multimodal --max-mamba-cache-size 8` and set `SGLANG_TPU_VIT_PRECOMPILE_SIZES=` (empty). We also set `TORCH_TPU_INTERNAL_ENABLE_REASSOCIATE_NORM_WEIGHTS=0` before compilation so libtt could fuse RMSNorm. The [patched build](https://github.com/pcmoritz/libtt/commit/f6ee288527f4e89d04797b4018a61a7513a89d94) sets this by default.
- For [mixture-of-experts models](@/docs/pytorch-sglang.md#mixture-of-experts-models), we set `--ep-size` to the chip count.
- For four-chip Qwen3-8B-FP8 and both MoE models, we set `SGLANG_TPU_ENABLE_NN_MODULE_GUARD_FILTER=1` for the single-request and batched tables. This saves CPU time by skipping checks on model state that stays fixed after warmup. Leave it off if the model can change at runtime.

### Sampling with SGLang-TorchTPU

SGLang-TorchTPU can filter top-p and top-k with a 30-step search for a cutoff instead of sorting the vocabulary. The table shows tokens per second for one Qwen3-8B-FP8 request.

| Sampling parameters | 1 chip | 4 chips |
| --- | ---: | ---: |
| greedy (`temperature: 0`) | 44.3 | 115.0 |
| `temperature: 0.7` | 42.8 | 105.8 |
| `temperature: 0.7, top_p: 0.95` | 39.0 | 85.1 |
| `temperature: 0.7, top_k: 20` | 43.4 | 109.1 |
| `temperature: 0.7, top_p: 0.95, top_k: 20` | 42.3 | 102.8 |

Earlier libtt optimizations sped up [short loops](https://github.com/pcmoritz/libtt/pull/520), [reductions over vocabulary rows](https://github.com/pcmoritz/libtt/pull/521) and [tracing long eager operations](https://github.com/pcmoritz/libtt/pull/522).

### Batched throughput with SGLang-TorchTPU

Decode throughput on four chips with several requests in flight, as [above](#batched-throughput): each request sends a 19-token code prompt and generates 128 greedy tokens.

<p class="perf-key"><span class="perf-key-total">total</span> tokens per second across all requests, from sending them until the last one finishes, prefills included<br><span class="perf-key-decode">per user</span> each request's decode rate after its first token, the median over requests</p>

<table class="perf-table">
<thead><tr><th scope="col">Model</th><th scope="col">Metric</th><th scope="col">1 request</th><th scope="col">4 requests</th><th scope="col">8 requests</th><th scope="col">16 requests</th></tr></thead>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-8B-FP8">Qwen3-8B-FP8</a><span class="perf-arch">dense</span></th><td class="perf-metric">total</td><td>106</td><td>368</td><td>584</td><td>757</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>114.6</td><td>105.2</td><td>87.3</td><td>59.1</td></tr>
</tbody>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-14B-FP8">Qwen3-14B-FP8</a><span class="perf-arch">dense</span></th><td class="perf-metric">total</td><td>72</td><td>255</td><td>430</td><td>617</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>76.0</td><td>71.4</td><td>62.8</td><td>48.2</td></tr>
</tbody>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-32B-FP8">Qwen3-32B-FP8</a><span class="perf-arch">dense</span></th><td class="perf-metric">total</td><td>36</td><td>132</td><td>224</td><td>349</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>38.4</td><td>36.5</td><td>32.5</td><td>26.7</td></tr>
</tbody>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3.5-9B">Qwen3.5-9B</a><span class="perf-arch">hybrid</span></th><td class="perf-metric">total</td><td>77</td><td>256</td><td>391</td><td>512</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>85.5</td><td>75.9</td><td>61.9</td><td>43.6</td></tr>
</tbody>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3.8-27B-FP8">Qwen3.8-27B-FP8</a><span class="perf-arch">hybrid</span></th><td class="perf-metric">total</td><td>38</td><td>126</td><td>190</td><td>254</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>42.1</td><td>38.4</td><td>31.2</td><td>21.8</td></tr>
</tbody>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8">Qwen3-30B-A3B-FP8</a><span class="perf-arch">MoE</span></th><td class="perf-metric">total</td><td>95</td><td>322</td><td>506</td><td>665</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>103.8</td><td>93.7</td><td>76.1</td><td>53.4</td></tr>
</tbody>
<tbody>
<tr class="perf-total"><th scope="rowgroup" rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8">Qwen3.5-35B-A3B-FP8</a><span class="perf-arch">MoE</span></th><td class="perf-metric">total</td><td>78</td><td>249</td><td>364</td><td>465</td></tr>
<tr class="perf-decode"><td class="perf-metric">per user</td><td>88.3</td><td>76.9</td><td>59.5</td><td>40.4</td></tr>
</tbody>
</table>

The server ran with `--max-running-requests 16 --tpu-compile-bs 1 4 8 16 --torch-compile-max-bs 16`, the hybrid models with `--max-mamba-cache-size 32` and the mixture-of-experts models with `--ep-size 4`.

## Speculative decoding

### MTP

Qwen3.5 and Qwen3.8 checkpoints include a multi-token prediction (MTP) layer, which SGLang-JAX can run as the draft model: each step, the MTP layer proposes five tokens and the model checks them in one forward pass. Here is Qwen3.8-27B with its own MTP layer as the draft, one request at a time, in tokens per second:

| Request | Chips | Without draft | With draft | Speedup |
| --- | ---: | ---: | ---: | ---: |
| greedy, 5-token prompt | 4 | 46.0 | 119.8 | 2.6× |
| greedy, 19-token code request | 4 | 46.0 | 102.7 | 2.2× |
| greedy, 215-token summarization request | 4 | 45.7 | 56.8 | 1.2× |
| temperature 0.7, 5-token prompt | 4 | 42.8 | 100.7 | 2.4× |
| greedy, 5-token prompt | 2 | 26.7 | 72.2 | 2.7× |
| greedy, 19-token code request | 2 | 26.7 | 61.9 | 2.3× |
| greedy, 215-token summarization request | 2 | 26.6 | 38.6 | 1.5× |
| temperature 0.7, 5-token prompt | 2 | 25.6 | 53.5 | 2.1× |

The greedy text is the same with and without the draft, except for what the model writes on two chips after it has finished answering the summarization request (the requests ignore the end-of-sequence token). The speedup depends on how many of the proposed tokens the model accepts, which varies with the text: it is smallest on the summarization request. Sampling at temperature 0.7 keeps most of it.

SGLang-JAX supports it since [pull request #9](https://github.com/relativity-project/sglang-jax/pull/9). To turn it on, add these flags to the launch command and remove `--disable-overlap-schedule`:

```sh
  --speculative-algorithm EAGLE \
  --speculative-draft-model-path Qwen/Qwen3.8-27B \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 6 \
  --grammar-backend none \
  --max-total-tokens 4096
```

The draft model path is the model itself: SGLang-JAX loads its MTP layer and shares the model's embedding and LM head. We measured the numbers above with overlap scheduling, `JAX_DEFAULT_PRNG_IMPL=unsafe_rbg` and the same libtt and SGLang-JAX as above, without the draft as well as with it.

SGLang-TorchTPU uses the checkpoint's MTP layer to propose three tokens per step. These Qwen3.8-27B-FP8 measurements use the same requests as above, in tokens per second. The draft runs use the [libtt trace fix described above](#sglang-torchtpu).

| Request | Chips | Without draft | With draft | Speedup |
| --- | ---: | ---: | ---: | ---: |
| greedy, 5-token prompt | 4 | 42.2 | 85.7 | 2.0× |
| greedy, 19-token code request | 4 | 42.1 | 92.8 | 2.2× |
| greedy, 215-token summarization request | 4 | 42.0 | 75.9 | 1.8× |
| temperature 0.7, 5-token prompt | 4 | 40.0 | 65.6 | 1.6× |
| greedy, 5-token prompt | 2 | 25.2 | 53.2 | 2.1× |
| greedy, 19-token code request | 2 | 25.2 | 49.5 | 2.0× |
| greedy, 215-token summarization request | 2 | 25.1 | 47.1 | 1.9× |
| temperature 0.7, 5-token prompt | 2 | 24.4 | 37.4 | 1.5× |

The server reported an average acceptance length of 3.1 tokens per step on four chips and 2.9 on two. Greedy output matched throughout on the short prompt. On code and summarization, the outputs with and without the draft first differed after 132 to 520 characters. With `temperature: 0.7, top_p: 0.95, top_k: 20`, decode reached 55.7 tokens/s on four chips and 33.3 on two. The five two-chip runs with those filters ranged from 28.1 to 48.5 tokens/s. Speed varies with how well the draft predicts the generated text.

Add these flags to the [SGLang-TorchTPU launch command](@/docs/pytorch-sglang.md#hybrid-models) to enable MTP.

```sh
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4
```

SGLang-TorchTPU loads the MTP layer from the same checkpoint, so you can omit the draft model path.

### DFlash

[DFlash](https://github.com/relativity-project/sglang-jax/blob/main/docs/features/speculative_decoding.md) speculative decoding works on one chip with Qwen3 models. Here is Qwen3-8B with the [z-lab/Qwen3-8B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16) draft model, in tokens per second:

| Prompt | Without draft | With draft | Speedup |
| --- | ---: | ---: | ---: |
| 19-token code request | 44.6 | 114.7 | 2.6× |
| 215-token summarization request | 43.8 | 58.3 | 1.3× |

To turn it on, add these flags to the launch command:

```sh
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path z-lab/Qwen3-8B-DFlash-b16 \
  --speculative-num-steps 1 \
  --speculative-eagle-topk 1 \
  --grammar-backend none \
  --max-total-tokens 4096
```

Keep `--disable-overlap-schedule` from the recipe with these flags: SGLang-JAX only runs DFlash with overlap scheduling when `--speculative-num-draft-tokens` is one more than `--speculative-num-steps`. We measured the numbers above with `--disable-overlap-schedule` and the same libtt and SGLang-JAX as above.

SGLang-TorchTPU runs DFlash on one chip too. Qwen3-8B-FP8 with the same draft, in tokens per second:

| Prompt | Without draft | With draft | Speedup |
| --- | ---: | ---: | ---: |
| 19-token code request | 44.2 | 76.2 | 1.7× |
| 215-token summarization request | 43.4 | 56.2 | 1.3× |

The server reported an average acceptance length of 2.9 tokens per step. With and without the draft, greedy text first differed after 189 characters on code and 479 on summarization. Add `--speculative-algorithm DFLASH --speculative-draft-model-path z-lab/Qwen3-8B-DFlash-b16 --max-total-tokens 4096` to the [SGLang-TorchTPU launch command](#sglang-torchtpu).

## Run a model

Start from the multi-chip command in the [inference recipe](@/docs/inference.md#use-several-chips) and change `--model-path` and `--tp-size`. If your requests sample, also set `JAX_DEFAULT_PRNG_IMPL=unsafe_rbg` (see [Sampling](#sampling)). The mixture-of-experts models also need `--moe-backend fused`. Qwen3.5 and Qwen3.8 also need CPU builds of PyTorch and torchvision; add `--with "torch" --with "torchvision" --index "https://download.pytorch.org/whl/cpu" --index-strategy unsafe-best-match`.

Qwen3.8-Flash-Next also needs safetensors with [pull request #862](https://github.com/safetensors/safetensors/pull/862) until it is merged, so that its weights stay in the memory-mapped checkpoint instead of being copied into RAM. SGLang-JAX pins an older safetensors, which `uv run` can't override, so install everything into an environment with the override instead (building safetensors from source needs a Rust toolchain):

```sh
echo 'safetensors @ git+https://github.com/pcmoritz/safetensors.git@numpy-zero-copy#subdirectory=bindings/python' > overrides.txt
uv venv --python 3.12 flash-next
uv pip install --python flash-next/bin/python \
  "sglang-jax @ git+https://github.com/relativity-project/sglang-jax.git#subdirectory=python" \
  "jax-tt-plugin" "jax==0.11.1" "jaxlib==0.11.1" "torch" "torchvision" \
  --index "https://download.pytorch.org/whl/cpu" \
  --index-strategy unsafe-best-match \
  --override overrides.txt
```

Then run the multi-chip command with `flash-next/bin/python -m sgl_jax.launch_server` in place of `uv run ... -m sgl_jax.launch_server`, with `--model-path Qwen/Qwen3.8-Flash-Next` and `--tp-size 4`.

## How we measure

[serving_bench.py](../examples/serving_bench.py) takes this page's measurements against a running server, SGLang-JAX or SGLang-TorchTPU, launched as described above. It needs only Python's standard library:

```sh
curl -fLO https://relativity.cc/examples/serving_bench.py
python3 serving_bench.py single --sampled   # one request at a time
python3 serving_bench.py batched            # 1, 4, 8 and 16 requests at once
```

- **Requests:** every request streams its output and generates exactly 128 tokens, greedy (`temperature: 0`) unless it samples, with `ignore_eos` so that it doesn't stop early. The prompts are `The capital of France is` (5 tokens), a 19-token code request and a 215-token summarization request; the script has their text.
- **Single requests:** each prompt runs twice to warm up and then five times, and the tables show the medians. Decode is the 5-token prompt's tokens after the first, divided by the time from its first streamed token to its last. First token is the time from sending the 215-token prompt to its first streamed token, so it includes the prefill. Sampled decode uses the 5-token prompt. [MTP](#mtp) and [DFlash](#dflash) use the same measurement with the code and summarization requests as well.
- **Batched:** the script sends n copies of the code request at once. Total throughput is the requests' 128 × n tokens divided by the time from sending them until the last one finishes, so it includes the prefills and any wait for a free slot. Per user is the median of the requests' decode rates, each measured from the request's own first token, as for single requests. Total is therefore lower than n times per user; at 16 requests, the prefills take a larger share of the time. For each request count, the script runs at least two warmup batches to let the server compile new batch shapes. It stops warming up after two consecutive batches return every first token within two seconds or after 12 warmups. The tables show the median of the three batches after that.

Each configuration gets a fresh server on chips that were just reset.

## Known gaps

- DFlash doesn't compile on more than one chip yet, and doesn't support Qwen3-14B, Qwen3.5 or Qwen3.8 drafts.
- SGLang-JAX doesn't run the MTP layers of mixture-of-experts checkpoints as drafts yet.
- To use a single chip of a QuietBox, you need a single-chip mesh descriptor in `TT_MESH_GRAPH_DESC_PATH`.
- Qwen3.8-Flash-Next's first request after a start takes about two minutes, while its weights are read from the checkpoint and prepared on the chips.
- Qwen3.8-Flash-Next's QSA layers attend densely, which matches the model only while a request's context is at most 2,051 tokens.
