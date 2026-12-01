# Multi-Modal Data Processing

To enable various optimizations in vLLM such as [chunked prefill](../configuration/optimization.md#chunked-prefill) and [prefix caching](../features/automatic_prefix_caching.md), we use [BaseMultiModalProcessor][vllm.multimodal.processing.BaseMultiModalProcessor] to provide the correspondence between placeholder feature tokens (e.g. `<image>`) and multi-modal inputs (e.g. the raw input image) based on the outputs of HF processor.

In vLLM's rendering pipeline (see [BaseRenderer][vllm.renderers.base.BaseRenderer]), tokenization is performed as a separate step before multi-modal processing. Therefore, `BaseMultiModalProcessor` needs to recreate the output of calling HF processor end-to-end, while not being able to see the original text. This is achieved through **Dummy Input Text** and **Prompt Update Detection**.

## Dummy Input Text

Since Transformers 5.10, `ProcessorMixin` now allows multi-modal inputs to be passed by themselves. However, certain subclasses (such as `ChameleonProcessor`) and older out-of-tree implementations may still define their own `__call__` method that assumes the presence of text with corresponding placeholder tokens. This causes a problem as we don't have the original text anymore to pass to these processors.

To work around this, each model defines how to generate dummy text based on the number of multi-modal inputs, via [get_dummy_text][vllm.multimodal.processing.BaseDummyInputsBuilder.get_dummy_text], which its override of [_get_hf_mm_text][vllm.multimodal.processing.BaseMultiModalProcessor._get_hf_mm_text] returns. [_get_hf_mm_inputs][vllm.multimodal.processing.BaseMultiModalProcessor._get_hf_mm_inputs] adds this text and `truncation=False` to the normalized HF inputs. The truncation setting is attached only to calls that use dummy text, so unrelated processor calls do not receive a text-specific option.

HF processing is split into four overridable stages:

1. [_get_hf_mm_inputs][vllm.multimodal.processing.BaseMultiModalProcessor._get_hf_mm_inputs] extracts and normalizes processor data, kwargs, and passthrough data. It centrally renames vLLM's `audios` field to the standard HF `audio` keyword; processors that require another spelling can adapt it in an override.
2. [_call_hf_processor][vllm.multimodal.processing.BaseMultiModalProcessor._call_hf_processor] invokes the HF processor. Models can override it when they use a different callable or need separate construction and invocation kwargs.
3. [_finalize_hf_mm_data][vllm.multimodal.processing.BaseMultiModalProcessor._finalize_hf_mm_data] merges passthrough fields into the processed output. It lazily creates an empty output when there is no processor data.
4. [_postprocess_hf_mm_data][vllm.multimodal.processing.BaseMultiModalProcessor._postprocess_hf_mm_data] performs model-specific output transformations after passthrough fields have been merged.

This division lets most models customize one stage without reimplementing [_apply_hf_processor_main][vllm.multimodal.processing.BaseMultiModalProcessor._apply_hf_processor_main]. Implementations that genuinely require multiple processor calls or manually construct their complete output may still override that method, but must use `_get_hf_mm_inputs` and `_finalize_hf_mm_data` to retain the common input and output behavior.

## Prompt Update Detection

One of the main responsibilities of HF processor is to update the prompt with placeholder tokens. For example:

- Insert feature placeholder tokens (e.g. `<image><image>...<image>`, the number of which equals to the feature size) at the start of the string.
- Replace existing input placeholder tokens (e.g. `<image>` for a single image) with feature placeholder tokens (e.g. `<image><image>...<image>`, the number of which equals to the feature size).

The information about which tokens have been updated is key to finding the correspondence between placeholder feature tokens and multi-modal inputs.

Since we call HF processor without the input text, we have to perform this update by ourselves. In vLLM, we represent the necessary information using [PromptUpdate][vllm.multimodal.processing.PromptUpdate] in [_get_prompt_updates][vllm.multimodal.processing.BaseMultiModalProcessor._get_prompt_updates], and apply them via [_apply_prompt_updates][vllm.multimodal.processing.BaseMultiModalProcessor._apply_prompt_updates].

Some HF processors additionally transform the prompt itself regardless of the multi-modal inputs (such as `ChameleonProcessor` appending a sep token for chat mode). Since the prompt tokens likewise bypass the HF processor, such transformations are replicated via [_postprocess_prompt][vllm.multimodal.processing.BaseMultiModalProcessor._postprocess_prompt] before the prompt updates are located or applied.

## Processor Output Caching

Some HF processors, such as the one for Qwen2-VL, are [very slow](https://github.com/vllm-project/vllm/issues/9238). To alleviate this problem, we cache the multi-modal outputs of HF processor to avoid processing the same multi-modal input (e.g. image) again.

When new data is passed in, we first check which items are in the cache, and which ones are missing. The missing items are passed into the HF processor in a single batch and cached, before being merged with the existing items in the cache.

## Speeding Up Multi‑Modal Data Processing

### Fused Normalisation on the Device

To accelerate the multi‑modal data pipeline (decoding, resizing, normalisation, and rescaling), we offload the **normalisation and rescaling** steps from the CPU to the device and optimises data movement.

#### Fusing Normalisation and Rescaling on the GPU

Traditionally, the CPU would divide pixel values by 255, then subtracts the mean and divides by the standard deviation. We fuse these steps into a single per-channel affine transform on the device.

`FusedMMInputNorm` dispatches to `fused_mm_input_norm_triton` on CUDA, which applies:

    y = x * weight[c] + bias[c]
      = (x * rescale_factor - image_mean[c]) / image_std[c]

with:

    weight[c] = rescale_factor / image_std[c]
    bias[c]   = -image_mean[c] / image_std[c]

The kernel accepts `uint8`, `float16`, `bfloat16` and `float32` inputs. The `uint8` path is the primary fast path: raw bytes travel to the device unprocessed, and the rescale factor is folded into `weight` — no separate divide-by-255 step. Compute is always done in fp32 inside the kernel.

#### Optimized Data Path

    Before: CPU decode → CPU resize → CPU rescale (÷255) → CPU normalize
            → cast to bf16 → PCIe (2 B/elem) → GPU

    After:  CPU decode → CPU resize → uint8 pixel_values
            → PCIe (1 B/elem) → GPU fused affine (fp32 compute) → bf16

The transfer path **Entrypoint (API server / offline LLM) → Engine Core(scheduler + workers) → Device Memory** stays in `uint8`. On the device,`fused_mm_input_norm_triton` computes in fp32 internally and writes the requested `visual_dtype` (a per-call argument to `forward_*`, commonly `bf16`) directly, without materialising a global fp32 intermediate.

#### Toggle: `mm_device_do_normalize`

GPU-side fusion is controlled by `multimodal_config.mm_device_do_normalize`:

- When `True`, normalisation and rescaling are done on the GPU using the `FusedMMInputNorm` layer; when `False`, we fall back to the old CPU‑side path.
- The flag is **enabled by default** for all models that support it.
- Currently, it’s on by default for these architectures:

| name                       | Architecture                               | Example HF Models                                     |
| -------------------------- | ------------------------------------------ | ----------------------------------------------------- |
| `deepseek-v4`              | `DeepseekV4ForConditionalGeneration`       | `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp`            |
| `deepseek-v4.1`            | `DeepseekV41ForCausalLM`                   | `deepseek-ai/DeepSeek-V4.1-Flash`                     |
| `gemma-3`                  | `Gemma3ForConditionalGeneration`           | `google/gemma-3-4b-it`, etc.                          |
| `gemma-4`                  | `Gemma4ForConditionalGeneration`           | `google/gemma-4-E2B-it`, etc.                         |
| `glm-4v`                   | `Glm4vForConditionalGeneration`            | `zai-org/GLM-4.1V-9B-Thinking`, etc.                  |
| `glm-ocr`                  | `GlmOcrForConditionalGeneration`           | `zai-org/GLM-OCR`                                     |
| `intern-s1-pro`            | `InternS1ProForConditionalGeneration`      | `internlm/Intern-S1-Pro`                              |
| `intern-s2-mobius`         | `InternS2MobiusForConditionalGeneration`   | `internlm/Intern-S2-Mobius`                           |
| `kimi-k2.5`                | `KimiK25ForConditionalGeneration`          | `moonshotai/Kimi-K2.5`, etc.                          |
| `kimi-k3`                  | `KimiK3ForConditionalGeneration`           | `moonshotai/Kimi-K3`                                  |
| `llama-nemotron-vl-embed`  | `LlamaNemotronVLForEmbedding`              | `nvidia/llama-nemotron-embed-vl-1b-v2`                |
| `llama-nemotron-vl-rerank` | `LlamaNemotronVLForSequenceClassification` | `nvidia/llama-nemotron-rerank-vl-1b-v2`               |
| `llava-onevision`          | `LlavaOnevisionForConditionalGeneration`   | `llava-hf/llava-onevision-qwen2-0.5b-ov-hf`, etc.     |
| `mistral3`                 | `Mistral3ForConditionalGeneration`         | `mistralai/Mistral-Small-3.2-24B-Instruct-2506`, etc. |
| `nano-nemotron-vl`         | `NemotronH_Nano_VL_V2`                     | `nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16`          |
| `nano-nemotron-omni`       | `NemotronH_Nano_Omni_Reasoning_V3`         | `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4` |
| `nemotron-omni`            | `NemotronH_Omni_Reasoning_V3`              | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` |
| `nemotron-parse`           | `NemotronParseForConditionalGeneration`    | `nvidia/NVIDIA-Nemotron-Parse-2.0`, etc.              |
| `qwen2-vl`                 | `Qwen2VLForConditionalGeneration`          | `Qwen/Qwen2-VL-2B-Instruct`, etc.                     |
| `qwen2.5-omni`             | `Qwen2_5OmniModel`                         | `Qwen/Qwen2.5-Omni-3B`, etc.                          |
| `qwen2.5-vl`               | `Qwen2_5_VLForConditionalGeneration`       | `Qwen/Qwen2.5-VL-3B-Instruct`, etc.                   |
| `qwen3-omni`               | `Qwen3OmniMoeForConditionalGeneration`     | `Qwen/Qwen3-Omni-30B-A3B-Instruct`, etc.              |
| `qwen3-vl`                 | `Qwen3VLForConditionalGeneration`          | `Qwen/Qwen3-VL-4B-Instruct`, etc.                     |
| `qwen3-vl-moe`             | `Qwen3VLMoeForConditionalGeneration`       | `Qwen/Qwen3-VL-30B-A3B-Instruct`, etc.                |
| `qwen3.5`                  | `Qwen3_5ForConditionalGeneration`          | `Qwen/Qwen3.5-0.8B`, etc.                             |
| `qwen3.5-moe`              | `Qwen3_5MoeForConditionalGeneration`       | `Qwen/Qwen3.5-35B-A3B`, etc.                          |
| `qwen4-exp`                | `Qwen4ExpForConditionalGeneration`         | `Qwen/Qwen3.8-Flash-Next`                             |

#### Key Properties and Gains

- **CPU offload & 50% PCIe savings** — normalisation/rescaling leaves the CPU entirely; sending `uint8` (1 byte) instead of `bf16` (2 bytes) halves transfer volume.
- **Single-pass fusion** — `y = x * weight[c] + bias[c]` in one kernel launch via `fused_mm_input_norm_triton`; input is read in its native dtype (`uint8`).
- **float32 compute for free** — arithmetic runs in fp32 inside the kernel regardless of I/O dtypes. Accuracy matches fp32, with no extra bandwidth: intermediates stay in registers, and no global fp32 tensor is materialised.
- **Preallocated output with batch-dim padding** — callers can pass a larger buffer; only the leading `N` rows are written, so buffers are reusable across calls.

#### Resizing on the Device (Nemotron VL)

With `mm_device_do_normalize`, most models still resize images and video frames on the CPU, in `uint8`. Nemotron VL models (`NemotronH_Nano_VL_V2` and the Nemotron Omni architectures above) can resize them on the GPU instead, with [CV-CUDA](https://github.com/CVCUDA/CV-CUDA). This is opt-in and needs CV-CUDA, which the `cvcuda` extra installs (`cvcuda-cu13`, or `cvcuda-cu12` for vLLM built with CUDA 12):

```bash
pip install "vllm[cvcuda]"
vllm serve nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4 \
    --trust-remote-code --mm-processor-kwargs '{"device_resize": true}'
```

The API server then sends the decoded `uint8` pixels at their source resolution. On the GPU, CV-CUDA resizes them (bicubic, antialiased, `uint8` in and out) and reformats them to NCHW; `FusedMMInputNorm` then casts, rescales and normalizes them exactly as it does for the CPU path. This covers dynamic-resolution images and video frames. The pixels are uploaded on a stream of their own, so the upload does not wait for the steps already queued on the model's stream; the resize kernels are queued on the model's stream after it. CV-CUDA's scratch buffer is capped at 512 MiB and reserved during the startup memory profile.

#### Resizing on the Device (Qwen3.5)

Qwen3.5 dense and MoE vision-language models have an opt-in CV-CUDA preprocessing path under development. It uses the public CV-CUDA **v0.19.0 release**, with bicubic antialiased resizing, FP32 intermediates and a single round/clamp to RGB8. It does not use per-axis integer correction. Full processor, model and serving validation remain required; the examples do not establish deployment acceptance. The path is **off by default**:

```bash
pip install "vllm[cvcuda]"
vllm serve Qwen/Qwen3.5-4B --mm-processor-kwargs '{"device_resize": true}'
```

The same option applies to larger checkpoints. For example, on a host with enough GPU memory for the BF16 weights and runtime buffers:

```bash
vllm serve Qwen/Qwen3.5-122B-A10B --dtype bfloat16 --tensor-parallel-size 4 \
    --max-model-len 16384 --mm-processor-kwargs '{"device_resize": true}'
```

This requires CUDA, the optional CV-CUDA dependency, torchvision preprocessing, and `mm_device_do_normalize=True`. It accepts decoded RGB `uint8` images and videos with bicubic antialiased resizing. It cannot be enabled only on an individual request, because the engine must account for its memory at startup. Requests can disable it with `device_resize: false`.

The API server uses the Hugging Face processor's shape logic on metadata-only tensors, preserving its target grids, frame sampling, per-frame pixel caps, timestamps, and prompt expansion without resizing or packing pixels on the CPU. It sends source-resolution pixels to the model, which resizes and packs Qwen's spatial and temporal patches on the GPU. Odd frame counts repeat the final frame, matching the reference processor.

The `cvcuda` extra and Qwen CI pin the public CV-CUDA v0.19.0 wheel matching the CUDA major version. Development wheels, patched operators and rewritten wheel metadata are not prerequisites. Qwen uses the same shared direct resize path as Nemotron: public bicubic antialiased `TvResize`, followed by `Reformat` to NCHW. The resize keeps FP32 intermediates and rounds/clamps to `uint8` once. Qwen does not request per-axis `uint8` quantization and does not build CPU coefficient/error-bound tables or run integer correction. The previous exact CPU-`uint8` implementation and its evidence remain historical; they do not qualify this direct path.

The Qwen-specific compatibility guard also admits version **0.20.0** for a separate snapshot evaluation lane: CV-CUDA `rel/v0.20.x` at `f4cd27d5d4ed73a4a134973d769aac8fd18e77dc`. This snapshot is distinct from the released v0.19.0 dependency; the default extra and CI pin remain unchanged. Both versions require matching module/distribution versions and the public resize, reformat, tensor, stream and cubic-interpolation APIs. RC, development, beta and local-version suffixes are not admitted. An accepted version/API contract does not attest wheel provenance or establish numerical, memory/stream, model or serving correctness. The new direct Qwen path requires fresh GPU qualification for both versions; previous exact-correction results are not evidence for it.

The pixel criterion follows the merged Nemotron integration (upstream PR65941): CPU FP32 bicubic antialiased interpolation with `align_corners=False`, rounded/clamped to `uint8`, versus the public CV-CUDA result. Maximum absolute pixel error must be at most one level and the differing-pixel fraction must be strictly less than `1e-3`. Exceeding either bound fails validation; exact torchvision v2 CPU-`uint8` resize equality is not required by this criterion. Shape/grids, source pixels, identity-resize patch packing, temporal padding, timestamps, normalization settings and chunk-to-chunk/stream lifetime checks remain exact. Actual-weight paired model accuracy, memory/stream correctness and end-to-end serving validation remain required and pending; the pixel criterion is not an accuracy waiver.

The Nemotron shared helper prefers frame chunks of at most 256 MiB of source pixels and limits native resize scratch to 512 MiB. This is a soft frame-chunk limit: an indivisible frame and full output/caller-owned GPU tensors are additional allocations, not an enforced 384 MiB total-temporary cap. Extreme frames that exceed native scratch individually are rejected by that existing helper; the former exact-correction orthogonal tiler is not used. Host frames upload on a dedicated stream with CUDA Array Interface stream ownership; default-stream ordering and lifetime/memory regression tests remain required. Startup reserves a 384 MiB tensor allowance and warms the same public resize/reformat path, including its native scratch. Qwen uses the same direct native resize/reformat algorithm as Nemotron; no coefficient/correction route. Encoder CUDA graphs are disabled for this opt-in mode; language-model CUDA graphs are unaffected.

Consecutive raw images with matching source shape, device, dtype and target grid are resized together, then packed in their original item order. Grouping prefers at most 256 MiB each of source and resized tensor storage; an indivisible image remains admissible subject to the shared helper's existing native scratch limit. Mixed shapes/grids/devices split groups without reordering, while video padding and packing stay per clip. A compatible 32-image processor/model input reaches the shared public resize helper with a real NHWC batch of 32 when these budgets permit; the helper still bounds its native scratch by chunking internally.

Tests cover this actual 32-image processor-to-patchifier route, observe the real shared-helper batch shape without replacing its implementation, and require chunked/full-result equality and the same strict pixel criterion. CPU controls validate grouping, budgets, item order and stock grids. These are not observed serving vision-encoder batch32 acceptance, which still needs encoder input provenance and full model evaluation. Serving concurrency32 alone proves neither image-processor batching nor vision batching.

#### Frontend CV-CUDA Preprocessing (Qwen3.5 and Cosmos3)

Qwen3.5 dense/MoE, Cosmos3 Nano/Super reasoners, and Cosmos3 Edge can also
resize and pack images and video frames in the frontend. Enable this placement
at engine startup, alongside `device_resize`:

```bash
vllm serve Qwen/Qwen3.5-35B-A3B --mm-processor-kwargs \
    '{"device_resize": true, "device_resize_in_frontend": true}'
```

The same kwargs apply to the supported Cosmos3 checkpoints. Both options remain
off by default; `device_resize` alone keeps preprocessing in the model worker.
Requests cannot enable frontend placement unless the engine opted in. They can
still disable device resizing with `device_resize: false`.

Frontend placement requires CUDA-enabled Torch and CV-CUDA in every process
running the Hugging Face processor, with access to its current CUDA device.
The frontend uses the existing CV-CUDA resize/patchify functions and HF metadata
logic, then completes a blocking copy into compact, contiguous, pinned CPU
pixels before returning. Only processed pixels, grids and metadata are sent to
the model worker; raw source-resolution fields are omitted. The model does not
resize those pixels again. Qwen3.5 and Cosmos3 Nano/Super retain model-side
normalization; Edge's existing patchify normalization moves with patchify.

This is CPU tensor transport, not GPU IPC. Aggregation and IPC can change host
storage and pinning. Frontend CUDA contexts, scratch and the GPU-to-CPU copy
introduce costs of their own. Existing worker workspace reservations and
encoder-graph policies remain unchanged. End-to-end performance, memory and
model accuracy must be validated for the chosen deployment; the option does
not imply a speedup or memory reduction.

#### Device Resizing (Cosmos3 Nano/Super Reasoner)

The native `Cosmos3ForConditionalGeneration` reasoner has an opt-in CV-CUDA
image/video adapter for `nvidia/Cosmos3-Nano`, `nvidia/Cosmos3-Super`, and their
official FP8 variants. CPU resizing remains the default. The default installation
selects the public CV-CUDA 0.19.0 release: `cvcuda-cu13==0.19.0`, or
`cvcuda-cu12==0.19.0` for a vLLM wheel built with CUDA 12. The existing `cvcuda`
extra selects that exact release through normal dependency installation:

```bash
uv pip install 'vllm[cvcuda]'
```

The Cosmos resize adapter admits exact CV-CUDA `0.19.0` and `0.20.0` versions
only. The module and installed distribution versions must match, and public
`tvresize_into`, `reformat_into`, `as_tensor`, `as_stream`, and `Interp.CUBIC`
must be available. This check runs lazily, once per process, on the first
resize; importing `cvcuda` is not required by the default CPU or engine-placement
API-server paths. Frontend placement requires it in the frontend. Private,
prerelease, postrelease, and `0.21.0` versions are rejected. The selected
`0.20.0` comparison source is GitLab `rel/v0.20.x` commit
`f4cd27d5d4ed73a4a134973d769aac8fd18e77dc`; version/API admission is not runtime,
numerical, or serving qualification. A separately prepared `0.20.0` runtime must
use normal full dependency resolution rather than requesting the `0.19.0`-pinned
extra. The optional dependency and CI defaults remain public `0.19.0`.

The adapter uses the public `TvResize` bicubic-antialias operator on complete
NHWC RGB `uint8` frame batches, followed by public `Reformat` into NCHW. Compatible
image and video tensors are grouped by source shape, target shape and device,
without changing item order. There are no CPU coefficient/error tables,
per-axis correction kernels, private resize keywords or Torch resize fallbacks.
Nano/Super and Edge use the same direct adapter; the merged Nemotron path is
unchanged.

The intended device path requires CUDA and `mm_device_do_normalize=True`.
The API-server transport retains source-resolution CPU RGB `uint8`; the
stock processor still determines resize dimensions, grids, sampled frames,
timestamps, padding, and prompt tokens. The model uploads and resizes pixels,
packs Qwen3-VL spatial/temporal patches, and retains its existing input norm.
Contiguous interleaved RGB array/tensor inputs retain their original storage
instead of copying full-resolution pixels through channel-first buffers.
Raw pixels stay on CPU until upload; encoder CUDA graphs are disabled for this
opt-in path. Startup profiling charges CV-CUDA scratch and temporary buffers.
Larger source-resolution IPC/cache payloads and upload costs are trade-offs.

Pixel validation explicitly follows the merged Nemotron criterion: CPU FP32
bicubic antialias interpolation, rounded and clamped to `uint8` once after the
complete resize. Maximum absolute error must be at most one level and fewer
than 0.1% of pixels may differ. Grids, packing, timestamps, source identity and
normalization remain exact where their operations are exact.

This is not the stock CPU `uint8` pixel contract, which rounds and saturates an
intermediate axis. An independent CPU comparison across six pinned Cosmos
processor configurations found 18 of 24 image/video cases outside the new pixel
criterion, with up to 22 levels of difference and 23.6% differing pixels.
Those are reference-oracle differences, not measured model-accuracy results.
Full paired model accuracy remains required before accepting the deployment
trade-off; neither operator tolerance nor throughput proves accuracy.

The direct adapter bounds tensor temporaries to 384 MiB and native resize
scratch to 512 MiB by processing complete frame chunks. Two event-reused upload
slots backpressure an independent resize stream, not unrelated model work.
Full NCHW output and caller-owned GPU inputs are accounted separately. A frame
that cannot fit the temporary or native scratch budget is rejected, not resized
with cropped filtered axes or a correction fallback. Startup warms and charges
the same direct public operators and tensor allowance.

Genuine NHWC batch-32 operator tests and 32-item processor calls are separate
from serving concurrency and observed vision-encoder batches. Full installed
processor suites, stream/lifetime/memory checks, actual-weight accuracy and
paired serving measurements remain required; isolated operator controls are
not model TTFT results.

BF16 is the reference precision; official FP8 checkpoints are a deployment
option. Keep precision identical within baseline/CV-CUDA pairs. No standalone
NVFP4 checkpoint availability is inferred from NIM profiles.

Native vLLM's reasoner discards generation-only weights. Generator/VAE/simulation
integration requires separate runtime-specific preprocessing and actual model
evaluations; it is not provided by the reasoner adapters.

##### Super-FP8 Reasoner Evaluation Scope

The official [Cosmos3-Super-FP8 model card](https://huggingface.co/nvidia/Cosmos3-Super-FP8/blob/3f62010edec964e581cd5752c011d4e3b5d2d059/README.md)
documents a native vLLM reasoner separately from its vLLM-Omni generator.
The reasoner consumes images or video and produces text; do not pass `--omni`
or treat generator/VAE results as reasoner validation. As verified on November
20, 2026, the model revision is `3f62010edec964e581cd5752c011d4e3b5d2d059`.
The card's nominal **64B** count describes the combined checkpoint, not the
loaded reasoner. Its text configuration has 64 layers, hidden size 5120 and
intermediate size 25600, corresponding to a roughly **32B-class text tower**.
Actual retained tensor bytes, vision weights, quantization buffers, KV cache
and peak memory must still be measured on the loaded reasoner.

The checkpoint uses ModelOpt FP8 weights and activations in selected linear
layers, with excluded modules such as the vision encoder and output head.
The serialized text configuration's BF16 dtype does not mean the FP8 checkpoint
is a BF16 reference; do not substitute a BF16 checkpoint or add FP8 KV-cache
quantization without a separate evaluation.

At the pinned revisions, Super-FP8 and Nano's
`45666784803b3a7ad577e0def405f9afcc3bddb2` image and video processor JSONs
are byte-identical: Qwen3-VL processing, patch size 16, temporal patch size 2,
merge size 2, and RGB mean/std `[0.5, 0.5, 0.5]`. This establishes a shared
serialized preprocessing contract, **not** executed processor parity or model
accuracy. Tokenization, sampled frames/timestamps, packed tensors, normalization
and generated output require separate Super checks.

The first Super-FP8 evaluation target is one actual GB300 GPU, TP1, with
image/video-to-text loaded-model validation followed by concurrency 1/8/32,
three paired baseline/public-CV-CUDA trials each. Both arms must use the same
official FP8 checkpoint, effective engine settings, media bytes, sampling and
KV-cache precision. Record the actual GPU identity/memory, per-request streamed
TTFT, output tokens and latency, raw logprobs, and paired numerical/semantic
checks. A Nano run or published vendor performance table is not Super evidence.
These Super runtime, accuracy and serving checks remain pending; Nano, Edge,
BF16 and generator/VAE/simulation work remain separate parts of the full scope.

The original Torch 2.15 ARM dependency route is currently blocked before model
qualification. Its exact `nvidia-cusparselt-cu13==0.8.1` wheel has an aarch64
filename but an incompatible internal platform tag. As checked on November 20,
2026, [NVIDIA's Python package index](https://pypi.nvidia.com/nvidia-cusparselt-cu13/)
references the same original archive as PyPI, not a corrected same-version
wheel. [NVIDIA documents the upstream internal-tag defect](https://docs.nvidia.com/bionemo/inference-runtime/install/).
The native SDK redistribution is not a replacement for this Python dependency.
Do not retag the wheel, substitute `0.8.1.post1` for the exact dependency,
omit CUDA requirements, or ignore the ordinary UV compatibility failure to
declare this ARM route qualified. A separate genuine Torch 2.15 CPU-reference
environment can validate stock processor behavior, but cannot qualify the
CUDA/ARM runtime or establish Cosmos GPU, model or serving results.

#### Device Resizing (Cosmos3 Edge Reasoner)

`nvidia/Cosmos3-Edge` and its official FP8 variant use a separate adapter for
their SigLIP2 vision path. The same direct public CV-CUDA `TvResize`
bicubic-antialias operator (releases `0.19.0` and `0.20.0`, as above) is used on
`uint8` frames; there is no axis rounding or integer-correction stage. Do not
substitute a private native operator or Torch resize, or weaken a numerical
threshold.

Edge requires CUDA, the matching `vllm[cvcuda]` extra, and
`mm_device_do_normalize=False`, its native default. Unlike Nano/Super, the
adapter carries each item's effective rescale and normalization settings to
the worker. After CV-CUDA resize, the worker uses the stock rescale/normalize
operation and packs merge-window-major HWC patches. Edge does not replicate
image frames or pad videos to Nano/Super's temporal patch size.

The stock processor retains control of grids, sampling, timestamps, prompt
tokens and RGB conversion. Raw RGB and per-item settings stay on CPU until
worker processing. Contiguous interleaved image/video array/tensor inputs
retain their source storage; other layouts or color conversions can require
copies. CPU preprocessing remains the default, and explicit opt-out retains
the stock dense output. Source-resolution IPC/cache and upload costs, and the
same bounded CV-CUDA scratch allocation, apply to this path too.

CPU contract tests alone do not establish GPU numerical
parity, stream safety, actual-weight accuracy or TTFT/throughput improvements.
Evaluate Edge separately from Nano/Super, using the same model revision,
precision, inputs and server settings within each baseline/CV-CUDA pair.
