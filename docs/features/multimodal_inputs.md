# Multimodal Inputs

This page teaches you how to pass multi-modal inputs to [multi-modal models](../models/supported_models.md#list-of-multimodal-language-models) in vLLM.

!!! note
    We are actively iterating on multi-modal support. See [this RFC](https://github.com/vllm-project/vllm/issues/4194) for upcoming changes,
    and [open an issue on GitHub](https://github.com/vllm-project/vllm/issues/new/choose) if you have any feedback or feature requests.

!!! tip
    When serving multi-modal models, consider setting `--allowed-media-domains` to restrict domain that vLLM can access to prevent it from accessing arbitrary endpoints that can potentially be vulnerable to Server-Side Request Forgery (SSRF) attacks. You can provide a list of domains for this arg. For example: `--allowed-media-domains upload.wikimedia.org github.com www.bogotobogo.com`

    Also, consider setting `VLLM_MEDIA_URL_ALLOW_REDIRECTS=0` to prevent HTTP redirects from being followed to bypass domain restrictions.

    This restriction is especially important if you run vLLM in a containerized environment where the vLLM pods may have unrestricted access to internal networks.

## GLM-5.3-Flash

`zai-org/GLM-5.3-Flash` (`Glm5NextForConditionalGeneration`) requires the
Rust frontend for image and video inputs. Its Python multimodal preprocessor
has been removed. Enable the Rust frontend explicitly:

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve zai-org/GLM-5.3-Flash
```

You can also use `vllm-rs serve zai-org/GLM-5.3-Flash`. Selecting
`--tokenizer-mode glm5_next` alone does not enable the Rust frontend.
Python `LLM` and the Python API server reject multimodal initialization for
this checkpoint. For Python text-only inference, set
`limit_mm_per_prompt={"image": 0, "video": 0}` in `LLM`, or pass
`--limit-mm-per-prompt '{"image": 0, "video": 0}'` to `vllm serve`.

## Offline Inference

To input multi-modal data, follow this schema in [vllm.inputs.PromptType][]:

- `prompt`: The prompt should follow the format that is documented on HuggingFace.
- `multi_modal_data`: This is a dictionary that follows the schema defined in [vllm.inputs.MultiModalDataDict][].

### Image Inputs

You can pass a single image to the `'image'` field of the multi-modal dictionary, as shown in the following examples:

??? code

    ```python
    from vllm import LLM

    llm = LLM(model="llava-hf/llava-1.5-7b-hf")

    # Refer to the HuggingFace repo for the correct format to use
    prompt = "USER: <image>\nWhat is the content of this image?\nASSISTANT:"

    # Load the image using PIL.Image
    image = PIL.Image.open(...)

    # Single prompt inference
    outputs = llm.generate({
        "prompt": prompt,
        "multi_modal_data": {"image": image},
    })

    for o in outputs:
        generated_text = o.outputs[0].text
        print(generated_text)

    # Batch inference
    image_1 = PIL.Image.open(...)
    image_2 = PIL.Image.open(...)
    outputs = llm.generate(
        [
            {
                "prompt": "USER: <image>\nWhat is the content of this image?\nASSISTANT:",
                "multi_modal_data": {"image": image_1},
            },
            {
                "prompt": "USER: <image>\nWhat's the color of this image?\nASSISTANT:",
                "multi_modal_data": {"image": image_2},
            }
        ]
    )

    for o in outputs:
        generated_text = o.outputs[0].text
        print(generated_text)
    ```

Full example: [examples/generate/multimodal/vision_language_offline.py](../../examples/generate/multimodal/vision_language_offline.py)

To substitute multiple images inside the same text prompt, you can pass in a list of images instead:

??? code

    ```python
    from vllm import LLM

    llm = LLM(
        model="microsoft/Phi-3.5-vision-instruct",
        trust_remote_code=True,  # Required to load Phi-3.5-vision
        max_model_len=4096,  # Otherwise, it may not fit in smaller GPUs
        limit_mm_per_prompt={"image": 2},  # The maximum number to accept
    )

    # Refer to the HuggingFace repo for the correct format to use
    prompt = "<|user|>\n<|image_1|>\n<|image_2|>\nWhat is the content of each image?<|end|>\n<|assistant|>\n"

    # Load the images using PIL.Image
    image1 = PIL.Image.open(...)
    image2 = PIL.Image.open(...)

    outputs = llm.generate({
        "prompt": prompt,
        "multi_modal_data": {"image": [image1, image2]},
    })

    for o in outputs:
        generated_text = o.outputs[0].text
        print(generated_text)
    ```

Full example: [examples/generate/multimodal/vision_language_multi_image_offline.py](../../examples/generate/multimodal/vision_language_multi_image_offline.py)

If using the [LLM.chat](../models/generative_models.md#llmchat) method, you can pass images directly in the message content using various formats: image URLs, PIL Image objects, or pre-computed embeddings:

??? code

    ```python
    from vllm import LLM
    from vllm.assets.image import ImageAsset

    llm = LLM(model="llava-hf/llava-1.5-7b-hf")
    image_url = "https://picsum.photos/id/32/512/512"
    image_pil = ImageAsset('cherry_blossom').pil_image
    image_embeds = torch.load(...)

    conversation = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hello! How can I assist you today?"},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": image_url},
                },
                {
                    "type": "image_pil",
                    "image_pil": image_pil,
                },
                {
                    "type": "image_embeds",
                    "image_embeds": image_embeds,
                },
                {
                    "type": "text",
                    "text": "What's in these images?",
                },
            ],
        },
    ]

    # Perform inference and log output.
    outputs = llm.chat(conversation)

    for o in outputs:
        generated_text = o.outputs[0].text
        print(generated_text)
    ```

Multi-image input can be extended to perform video captioning. We show this with [Qwen2-VL](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) as it supports videos:

??? code

    ```python
    from vllm import LLM

    # Specify the maximum number of frames per video to be 4. This can be changed.
    llm = LLM("Qwen/Qwen2-VL-2B-Instruct", limit_mm_per_prompt={"image": 4})

    # Create the request payload.
    video_frames = ... # load your video making sure it only has the number of frames specified earlier.
    message = {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "Describe this set of frames. Consider the frames to be a part of the same video.",
            },
        ],
    }
    for i in range(len(video_frames)):
        base64_image = encode_image(video_frames[i]) # base64 encoding.
        new_image = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
        message["content"].append(new_image)

    # Perform inference and log output.
    outputs = llm.chat([message])

    for o in outputs:
        generated_text = o.outputs[0].text
        print(generated_text)
    ```

#### Custom RGBA Background Color

When loading images with transparency (including RGBA images and PNGs with a tRNS chunk), vLLM converts them to RGB format. By default, transparent pixels are replaced with white background. You can customize this background color using the `rgba_background_color` parameter in `media_io_kwargs`.

??? code

    ```python
    from vllm import LLM

    # Default white background (no configuration needed)
    llm = LLM(model="llava-hf/llava-1.5-7b-hf")

    # Custom black background for dark theme
    llm = LLM(
        model="llava-hf/llava-1.5-7b-hf",
        media_io_kwargs={"image": {"rgba_background_color": [0, 0, 0]}},
    )

    # Custom brand color background (e.g., blue)
    llm = LLM(
        model="llava-hf/llava-1.5-7b-hf",
        media_io_kwargs={"image": {"rgba_background_color": [0, 0, 255]}},
    )
    ```

!!! note
    - The `rgba_background_color` accepts RGB values as a list `[R, G, B]` or tuple `(R, G, B)` where each value is 0-255
    - This setting affects images with transparency, including RGB PNGs with a transparent color; opaque RGB images are unchanged
    - If not specified, the default white background `(255, 255, 255)` is used for backward compatibility

#### Moondream3 Prompt Recipes { #moondream3-prompt-recipes }

`Moondream3ForCausalLM` supports two task-specific prompt formats:

- `query`: ask a question about the image.
- `caption`: generate a caption for the image.

```python
from vllm import LLM, SamplingParams
from vllm.assets.image import ImageAsset

llm = LLM(
    model="moondream/moondream3-preview",
    tokenizer="moondream/starmie-v1",
    trust_remote_code=True,
    max_model_len=2048,
    limit_mm_per_prompt={"image": 1},
)

image = ImageAsset("stop_sign").pil_image


def make_query_prompt(question: str) -> str:
    return (
        "<|endoftext|><image><|md_reserved_0|>query<|md_reserved_1|>"
        f"{question}<|md_reserved_2|>"
    )


def make_caption_prompt(length: str = "normal") -> str:
    return (
        "<|endoftext|><image><|md_reserved_0|>"
        f"describe<|md_reserved_1|>{length}<|md_reserved_2|>"
    )


query_out = llm.generate(
    {
        "prompt": make_query_prompt("What is shown in this image?"),
        "multi_modal_data": {"image": image},
    },
    SamplingParams(max_tokens=64, temperature=0),
)[0].outputs[0].text

caption_out = llm.generate(
    {
        "prompt": make_caption_prompt(),
        "multi_modal_data": {"image": image},
    },
    SamplingParams(max_tokens=100, temperature=0),
)[0].outputs[0].text

print("query:", query_out)
print("caption:", caption_out)
```

!!! note
    The native Moondream3 model also has `detect` and `point` skills. Those
    require custom coordinate decoding and are not exposed by this vLLM
    implementation.

### Video Inputs

You can pass a list of NumPy arrays directly to the `'video'` field of the multi-modal dictionary
instead of using multi-image input.

Instead of NumPy arrays, you can also pass `'torch.Tensor'` instances, as shown in this example using Qwen2.5-VL:

??? code

    ```python
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from qwen_vl_utils import process_vision_info

    model_path = "Qwen/Qwen2.5-VL-3B-Instruct"
    video_path = "https://content.pexels.com/videos/free-videos.mp4"

    llm = LLM(
        model=model_path,
        enforce_eager=True,
        limit_mm_per_prompt={"video": 1},
    )

    sampling_params = SamplingParams(max_tokens=1024)

    video_messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant.",
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this video."},
                {
                    "type": "video",
                    "video": video_path,
                    "total_pixels": 20480 * 28 * 28,
                    "min_pixels": 16 * 28 * 28,
                },
            ]
        },
    ]

    messages = video_messages
    processor = AutoProcessor.from_pretrained(model_path)
    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    image_inputs, video_inputs = process_vision_info(messages)
    mm_data = {}
    if video_inputs is not None:
        mm_data["video"] = video_inputs

    llm_inputs = {
        "prompt": prompt,
        "multi_modal_data": mm_data,
    }

    outputs = llm.generate([llm_inputs], sampling_params=sampling_params)
    for o in outputs:
        generated_text = o.outputs[0].text
        print(generated_text)
    ```

    !!! note
        'process_vision_info' is only applicable to Qwen2.5-VL and similar models.

Full example: [examples/generate/multimodal/vision_language_offline.py](../../examples/generate/multimodal/vision_language_offline.py)

#### Video Token Pruning

For supported models, vLLM can prune video tokens after the vision encoder to
reduce prefill time and KV cache usage, at some cost in accuracy. Set
`--video-pruning-rate <q>` to prune the fraction `q` of video tokens from each
video, and `--video-pruning-method` to choose the training-free algorithm:

- **`evs`** (Efficient Video Sampling, default): drops the tokens with the
  lowest temporal dissimilarity to the previous frame. The first frame is
  always fully retained.
- **`vidcom2`** (Video Compression Commander): scores tokens by similarity to
  video-level and frame-level feature centers and gives distinctive frames a
  larger share of the budget. At least one token per frame is retained.

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct \
    --video-pruning-rate 0.75 --video-pruning-method vidcom2
```

!!! note
    `evs` is supported by all models implementing multimodal pruning;
    `vidcom2` is currently supported by Qwen3-VL only. Unsupported combinations
    are rejected at startup. Enabling video pruning also disables encoder CUDA
    graphs, since the retained token count becomes data-dependent.

### Audio Inputs

You can pass a tuple `(array, sampling_rate)` to the `'audio'` field of the multi-modal dictionary.

You can also pass a one-dimensional `torch.Tensor` directly. vLLM detaches
the tensor, moves it to CPU, and converts it to a NumPy array before audio
processing, so tensors on CUDA devices and tensors with `requires_grad=True`
are supported.

Full example: [examples/generate/multimodal/audio_language_offline.py](../../examples/generate/multimodal/audio_language_offline.py)

#### Chunking Long Audio for Transcription

Speech-to-text models like Whisper have a maximum audio length they can process (typically 30 seconds). For longer audio files, vLLM provides a utility to intelligently split audio into chunks at quiet points to minimize cutting through speech.

```python
from vllm import LLM, SamplingParams
from vllm.multimodal.audio import split_audio
from vllm.multimodal.media.audio import load_audio

# Load long audio file
audio, sr = load_audio("long_audio.wav", sr=16000)

# Split into chunks at low-energy (quiet) regions
chunks = split_audio(
    audio_data=audio,
    sample_rate=sr,
    max_clip_duration_s=30.0,      # Maximum chunk length in seconds
    overlap_duration_s=1.0,         # Search window for finding quiet split points
    min_energy_window_size=1600,    # Window size for energy calculation (~100ms at 16kHz)
)

# Initialize Whisper model
llm = LLM(model="openai/whisper-large-v3-turbo")
sampling_params = SamplingParams(temperature=0, max_tokens=256)

# Transcribe each chunk
transcriptions = []
for chunk in chunks:
    outputs = llm.generate({
        "prompt": "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>",
        "multi_modal_data": {"audio": (chunk, sr)},
    }, sampling_params)
    transcriptions.append(outputs[0].outputs[0].text)

# Combine results
full_transcription = " ".join(transcriptions)
```

The `split_audio` function:

- Expects 1D mono audio (`load_audio` downmixes by default)
- Splits audio at quiet points to avoid cutting through speech
- Uses RMS energy to find low-amplitude regions within the overlap window
- Preserves all audio samples (no data loss)
- Supports any sample rate

#### Automatic Audio Channel Normalization

vLLM automatically normalizes audio channels for models that require specific audio formats. When loading audio with libraries like `torchaudio`, stereo files return shape `[channels, time]`, but many audio models (particularly Whisper-based models) expect mono audio with shape `[time]`.

**Supported models with automatic mono conversion:**

- **Whisper** and all Whisper-based models
- **Qwen2-Audio**
- **Qwen2.5-Omni** / **Qwen3-Omni** (inherits from Qwen2.5-Omni)
- **Ultravox**

For these models, vLLM automatically:

1. Detects if the model requires mono audio via the feature extractor
2. Converts multi-channel audio to mono using channel averaging
3. Handles both `(channels, time)` format (torchaudio) and `(time, channels)` format (soundfile)

**Example with stereo audio:**

```python
import torchaudio
from vllm import LLM

# Load stereo audio file - returns (channels, time) shape
audio, sr = torchaudio.load("stereo_audio.wav")
print(f"Original shape: {audio.shape}")  # e.g., torch.Size([2, 16000])

# vLLM automatically converts to mono for Whisper-based models
llm = LLM(model="openai/whisper-large-v3")

outputs = llm.generate({
    "prompt": "",
    "multi_modal_data": {"audio": (audio.numpy(), sr)},
})
```

No manual conversion is needed - vLLM handles the channel normalization automatically based on the model's requirements.

### Embedding Inputs

To input pre-computed embeddings belonging to a data type (i.e. image, video, or audio) directly to the language model,
pass a tensor of shape `(..., hidden_size of LM)` to the corresponding field of the multi-modal dictionary.
The exact shape depends on the model being used.

You must enable this feature via `enable_mm_embeds=True`.

!!! warning
    The vLLM engine may crash if incorrect shape of embeddings is passed.
    Only enable this flag for trusted users!

#### Image Embeddings

??? code

    ```python
    from vllm import LLM

    # Inference with image embeddings as input
    llm = LLM(model="llava-hf/llava-1.5-7b-hf", enable_mm_embeds=True)

    # Refer to the HuggingFace repo for the correct format to use
    prompt = "USER: <image>\nWhat is the content of this image?\nASSISTANT:"

    # For most models, `image_embeds` has shape: (num_images, image_feature_size, hidden_size)
    image_embeds = torch.load(...)

    outputs = llm.generate({
        "prompt": prompt,
        "multi_modal_data": {"image": image_embeds},
    })

    for o in outputs:
        generated_text = o.outputs[0].text
        print(generated_text)

    # Additional examples for models that require extra fields
    llm = LLM(
        "Qwen/Qwen2-VL-2B-Instruct",
        limit_mm_per_prompt={"image": 4},
        enable_mm_embeds=True,
    )
    mm_data = {
        "image": {
            # Shape: (total_feature_size, hidden_size)
            # total_feature_size = sum(image_feature_size for image in images)
            "image_embeds": torch.load(...),
            # Shape: (num_images, 3)
            # image_grid_thw is needed to calculate positional encoding.
            "image_grid_thw": torch.load(...),
        }
    }

    llm = LLM(
        "openbmb/MiniCPM-V-2_6",
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 4},
        enable_mm_embeds=True,
    )
    mm_data = {
        "image": {
            # Shape: (num_images, num_slices, hidden_size)
            # num_slices can differ for each image
            "image_embeds": [torch.load(...) for image in images],  
            # Shape: (num_images, 2)
            # image_sizes is needed to calculate details of the sliced image.
            "image_sizes": [image.size for image in images],
        }
    }
    ```

For Qwen3-VL, the `image_embeds` should contain both the base image embedding and deepstack features.

#### Audio Embedding Inputs

You can pass pre-computed audio embeddings similar to image embeddings:

??? code

    ```python
    from vllm import LLM
    import torch

    # Enable audio embeddings support
    llm = LLM(model="fixie-ai/ultravox-v0_5-llama-3_2-1b", enable_mm_embeds=True)

    # Refer to the HuggingFace repo for the correct format to use
    prompt = "USER: <audio>\nWhat is in this audio?\nASSISTANT:"

    # Load pre-computed audio embeddings, usually with shape:
    # (num_audios, audio_feature_size, hidden_size of LM)
    audio_embeds = torch.load(...)

    outputs = llm.generate({
        "prompt": prompt,
        "multi_modal_data": {"audio": audio_embeds},
    })

    for o in outputs:
        generated_text = o.outputs[0].text
        print(generated_text)
    ```

### Cached Inputs

When using multi-modal inputs, vLLM normally hashes each media item by content to enable caching across requests. You can optionally pass `multi_modal_uuids` to provide your own stable IDs for each item so caching can reuse work across requests without rehashing the raw content.

!!! warning
    vLLM does not check a provided UUID against the media. Requests that use the same UUID can share cached processor and encoder outputs when the rest of the cache key also matches and the entry is still cached. `media_io_kwargs` and `mm_processor_kwargs` are part of that key, and with `enable_tower_connector_lora` the encoder key also includes the LoRA adapter. The caller is not part of the key, so outputs can be shared across callers. If untrusted callers can choose UUIDs, read [Multimodal Media UUID Security](../usage/security.md#multimodal-media-uuid-security) first.

??? code

    ```python
    from vllm import LLM
    from PIL import Image

    # Qwen2.5-VL example with two images
    llm = LLM(model="Qwen/Qwen2.5-VL-3B-Instruct")

    prompt = "USER: <image><image>\nDescribe the differences.\nASSISTANT:"
    img_a = Image.open("/path/to/a.jpg")
    img_b = Image.open("/path/to/b.jpg")

    outputs = llm.generate({
        "prompt": prompt,
        "multi_modal_data": {"image": [img_a, img_b]},
        # Provide stable IDs for caching.
        # Requirements (matched by this example):
        #  - Include every modality present in multi_modal_data.
        #  - For lists, provide the same number of entries.
        #  - Use None to fall back to content hashing for that item.
        "multi_modal_uuids": {"image": ["sku-1234-a", None]},
    })

    for o in outputs:
        print(o.outputs[0].text)
    ```

Using UUIDs, you can also skip sending media data entirely if you expect cache hits for respective items. Note that the request will fail if the skipped media doesn't have a corresponding UUID, or if the UUID fails to hit the cache. If several skipped items miss the cache, the error names all of them by modality and index.

??? code

    ```python
    from vllm import LLM
    from PIL import Image

    # Qwen2.5-VL example with two images
    llm = LLM(model="Qwen/Qwen2.5-VL-3B-Instruct")

    prompt = "USER: <image><image>\nDescribe the differences.\nASSISTANT:"
    img_b = Image.open("/path/to/b.jpg")

    outputs = llm.generate({
        "prompt": prompt,
        "multi_modal_data": {"image": [None, img_b]},
        # Since img_a is expected to be cached, we can skip sending the actual
        # image entirely.
        "multi_modal_uuids": {"image": ["sku-1234-a", None]},
    })

    for o in outputs:
        print(o.outputs[0].text)
    ```

!!! note
    If both multimodal processor caching and prefix caching are disabled, vLLM skips content hashing and gives each item without a UUID a request-local ID. User-provided `multi_modal_uuids` are still used as given.

## Online Serving

Our OpenAI-compatible server accepts multi-modal data via the [Chat Completions API](https://platform.openai.com/docs/api-reference/chat). Media inputs also support optional UUIDs users can provide to uniquely identify each media, which is used to cache the media results across requests.

!!! warning
    The server uses a client's `uuid` as the cache identity of that media item and does not check it against the media. The examples below use the media URL as the UUID. That works in a trusted deployment only while each URL keeps serving the same media. If the content behind a URL can change, a cache hit can reuse outputs computed from the old media. If clients you do not trust share the server, follow [Multimodal Media UUID Security](../usage/security.md#multimodal-media-uuid-security).

!!! important
    A chat template is **required** to use Chat Completions API.
    For HF format models, the default chat template is defined inside `chat_template.json` or `tokenizer_config.json`.

    If no default chat template is available, we will first look for a built-in fallback in [vllm/transformers_utils/chat_templates/registry.py](../../vllm/transformers_utils/chat_templates/registry.py).
    If no fallback is available, an error is raised and you have to provide the chat template manually via the `--chat-template` argument.

    For certain models, we provide alternative chat templates inside [examples](../../examples).
    For example, VLM2Vec uses [examples/pooling/embed/template/vlm2vec_phi3v.jinja](../../examples/pooling/embed/template/vlm2vec_phi3v.jinja) which is different from the default one for Phi-3-Vision.

### Media Download Cache

Set `VLLM_MEDIA_CACHE` to a directory to cache media downloaded from URLs on disk.
This cache is disabled by default. If another request evicts an entry while it
is being read, vLLM downloads the media again. The source URL must still be
accessible when this happens.

### Image Inputs

Image input is supported according to [OpenAI Vision API](https://platform.openai.com/docs/guides/vision).
Here is a simple example using Phi-3.5-Vision.

First, launch the OpenAI-compatible server:

```bash
vllm serve microsoft/Phi-3.5-vision-instruct --runner generate \
  --trust-remote-code --max-model-len 4096 --limit-mm-per-prompt.image 2
```

Then, you can use the OpenAI client as follows:

??? code

    ```python
    import os
    from openai import OpenAI

    openai_api_key = "EMPTY"
    openai_api_base = "http://localhost:8000/v1"

    client = OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )

    # Single-image input inference

    # Public image URL for testing remote image processing
    image_url = "https://vllm-public-assets.s3.us-west-2.amazonaws.com/vision_model_images/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"

    # Create chat completion with remote image
    chat_response = client.chat.completions.create(
        model="microsoft/Phi-3.5-vision-instruct",
        messages=[
            {
                "role": "user",
                "content": [
                    # NOTE: The prompt formatting with the image token `<image>` is not needed
                    # since the prompt will be processed automatically by the API server.
                    {
                        "type": "text",
                        "text": "What’s in this image?",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url},
                        "uuid": image_url,  # Optional
                    },
                ],
            }
        ],
    )
    print("Chat completion output:", chat_response.choices[0].message.content)

    # Local image file path (update this to point to your actual image file)
    image_file = "/path/to/image.jpg"

    # Create chat completion with local image file
    # Launch the API server/engine with the --allowed-local-media-path argument.
    if os.path.exists(image_file):
        chat_completion_from_local_image_url = client.chat.completions.create(
            model="microsoft/Phi-3.5-vision-instruct",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "What’s in this image?",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"file://{image_file}"},
                        },
                    ],
                }
            ],
        )
        result = chat_completion_from_local_image_url.choices[0].message.content
        print("Chat completion output from local image file:\n", result)
    else:
        print(f"Local image file not found at {image_file}, skipping local file test.")

    # Multi-image input inference
    image_url_duck = "https://vllm-public-assets.s3.us-west-2.amazonaws.com/multimodal_asset/duck.jpg"
    image_url_lion = "https://vllm-public-assets.s3.us-west-2.amazonaws.com/multimodal_asset/lion.jpg"

    chat_response = client.chat.completions.create(
        model="microsoft/Phi-3.5-vision-instruct",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are the animals in these images?",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url_duck},
                        "uuid": image_url_duck,  # Optional
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url_lion},
                        "uuid": image_url_lion,  # Optional
                    },
                ],
            }
        ],
    )
    print("Chat completion output:", chat_response.choices[0].message.content)
    ```

Full example: [examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py](../../examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py)

!!! tip
    Loading from local file paths is also supported on vLLM: You can specify the allowed local media path via `--allowed-local-media-path` when launching the API server/engine,
    and pass the file path as `url` in the API request.

!!! tip
    There is no need to place image placeholders in the text content of the API request - they are already represented by the image content.
    In fact, you can place image placeholders in the middle of the text by interleaving text and image content.

!!! note
    By default, the timeout for fetching images through HTTP URL is `5` seconds.
    You can override this by setting the environment variable:

    ```bash
    export VLLM_IMAGE_FETCH_TIMEOUT=<timeout>
    ```

    For synchronous media fetching, vLLM limits response-body streaming and
    retries to twice the configured per-read timeout. This prevents a server
    that continuously sends a few response-body bytes from occupying a
    renderer worker indefinitely. The same limit applies to audio and video
    URLs using `VLLM_AUDIO_FETCH_TIMEOUT` and `VLLM_VIDEO_FETCH_TIMEOUT`.
    When a fetch exceeds this limit, the API returns HTTP 422 with `error.param`
    set to the request field that supplied the URL.

!!! note
    If an image, video or audio URL cannot be fetched, the request fails with HTTP 422 (`UnprocessableEntityError`).
    This covers 4xx responses from the media host, malformed URLs, and DNS failures, connection errors, timeouts
    and 5xx responses that persist after `VLLM_MEDIA_FETCH_MAX_RETRIES` attempts (default `3`).
    The Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) returns the same status after a single fetch attempt.

#### GPU Image Decoding with nvImageCodec

The optional `nvimagecodec` backend uses GPU decoding for simple RGB JPEG
inputs in Qwen3-VL, Qwen3.5 dense or MoE, Nemotron 3 Nano Omni,
Nemotron 3.5 Super VL, and Cosmos 3 Nano, Super or Edge model serving.
Install the CUDA-matched
extra and select it at startup:

```bash
pip install "vllm[nvimagecodec]"
vllm serve Qwen/Qwen3-VL-2B-Instruct \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --media-io-kwargs '{"image": {"backend": "nvimagecodec"}}'
```

The official `vllm-openai` CUDA serving image includes the dependency. The
backend accepts one structurally complete, EXIF-free, 8-bit RGB JPEG wider than
4 pixels and containing at most 8,294,400 pixels per prompt. It returns a
channels-first tensor directly to the model's image processor.
Nemotron support covers `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`
and `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`, including dynamic
resolution and CPU- or device-side normalization. Their processors consume
the shared RGB tensor directly without an intermediate Pillow image or extra
raw-RGB copy. For these Nemotron processors, the GPU decoder writes interleaved
RGB into the final pinned shared storage with a single device-to-host transfer;
the processor receives a zero-copy channels-first view. This avoids slower
planar uint8 CPU resizing without increasing the output slots or GPU reservation.
Other Nemotron model types are not enabled.
Cosmos support covers `nvidia/Cosmos3-Nano`, `nvidia/Cosmos3-Super` and
`nvidia/Cosmos3-Edge` using their existing understanding processors; it does not
enable world generation, video, audio or action modalities. Unsupported images
fail instead of falling back to Pillow. The backend requires the
generation runner and asynchronous
serving; pooling/scoring and the synchronous `LLM` API are not supported. It is
also unavailable with headless or render-only processes, Ray, and the Rust
frontend.

vLLM automatically reserves GPU memory for the decoder's two device arenas,
plugin workspace, and CUDA context, reducing the memory available to the KV
cache. With one API process the reservation is approximately 3.18 GiB; with
four API processes it remains approximately 3.18 GiB in total. These are
reservation estimates, not measured peak allocations or host-memory limits.

Selecting `nvimagecodec` always starts one supervised GPU decoder owner for
colocated API processes on Linux, including single-API serving. There is no
ownership option or per-API decoder alternative. The owner requires
`data_parallel_size=1`; DP placement/accounting has not been qualified, so DP
configurations fail explicitly rather than selecting the old architecture.
Pillow remains available for DP serving. Earlier per-API decoder measurements
are comparison baselines, not the current serving design.

```bash
vllm serve Qwen/Qwen3-VL-2B-Instruct --api-server-count 4 \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --media-io-kwargs '{"image": {"backend": "nvimagecodec"}}'
```

By default the shared owner decodes into its two reusable GPU arenas, then transfers each
image once directly into its final CUDA-registered POSIX shared-memory slot.
API processes receive completion metadata and view the same RGB storage: there
is no temporary host image or subsequent host-to-host RGB copy. Decoded RGB
still undergoes one GPU-to-host transfer; this is not GPU-resident CUDA IPC.
Registration pins host pages in the owner process, not additional decoder VRAM,
and does not promise that an API process's distinct mapping reports
`Tensor.is_pinned()` without its own CUDA registration.

The owner defaults to a global batch cap of 20, with one workspace and
context allowance (approximately 3.18 GiB total at the default cap), independent
of API count. Its per-API output region contains
`max(1, 2 * batch_cap // api_process_count)` maximum-size slots. Thus four APIs
at the default cap have ten slots each, totaling approximately 949 MiB of pinned
host capacity. Smaller caps may have at least one host slot per API; host RAM
is not included in the KV-cache deduction. GPU video decoding, when enabled,
still owns its separate per-API resources and contexts.

Slots are reusable only after the last tensor-storage view releases them.
Each API admits at most its region's slot count of pending or retained images.
Asynchronous image loads wait for a reusable slot instead of rejecting temporary
slot pressure with HTTP 503. Waiting does not occupy a media-loading worker,
allocate additional decoded RGB storage, or send extra JPEGs to the owner.
Canceled waiters do not consume admission credits, and owner failure wakes them.
Cancellation after submission holds its admission credit until decode completion
and slot release. Retaining a cancellation exception does not keep undelivered
RGB storage alive. Recoverable JPEG errors release their credit only after the
API acknowledges the error. Disconnected clients never have
their old region reused by replacement clients. CPU views remain readable
after their client closes. The owner drains copies, drops GPU image/DLPack
aliases, synchronizes queued frees, and unregisters host storage before teardown.
Owner failure rejects pending image requests and fails API health/startup;
nonzero owner exits and cleanup failures are surfaced rather than ignored.
The shared owner has a separate bounded 30-second resource-cleanup window,
even when the API request-shutdown timeout is zero. It ignores group-wide
`SIGTERM` and `SIGINT`, leaving the serving parent to stop APIs and request
ordered decoder cleanup over its control pipe. A stuck owner is forcibly killed
after its cleanup window and reported as a cleanup failure; unexpected owner
exits are not treated as successful shutdown.
The effective cap is fixed at startup and cannot be changed by per-request
media arguments. `ownership` is rejected at startup and per request. The owner
caps active registrations at the configured API count, bounds authentication
time, and retires disconnected peers only after cleanup. The local Unix socket
is authenticated and resides
in a private directory; this is same-host serving, not a remote decode endpoint.

The optional startup `batch_cap` limits the owner's JPEG decode batches,
both device arenas, and the per-API admission/retained-output slots. It must
be a positive integer no larger than 20, regardless of API count. Omitting it
or using `null` preserves the global default of 20.

```bash
--media-io-kwargs '{"image": {"backend": "nvimagecodec", "batch_cap": 1}}'
```

The same effective cap determines the nominal two-arena reservation. Reducing
it does not reduce workspace or context allowances, change the API process
count, or impose a hard allocator limit. Per-request `batch_cap` overrides
must resolve to the startup cap, including equivalent `null` and 20 settings
before initialization. A smaller cap can reduce throughput.

The default workspace allowance is 1664 MiB for the GPU owner, in addition to
640 MiB for context/runtime overhead and the nominal two-arena output payload.
These allowances are reserved once, regardless of API process count.
Deployments with allocation-trace evidence for their exact GPU, codec runtime,
input envelope, and process topology can override the workspace allowance:

```bash
--media-io-kwargs '{"image": {"backend": "nvimagecodec", "workspace_reservation_mib": 640}}'
```

The value must be a positive integer in MiB; omitting it or using `null` keeps
the default. It is fixed at startup, like the image backend. This changes the
KV-cache accounting allowance, **not** the decoder's allocation limit. A value
that is too small can cause GPU out-of-memory failures. Include transient and
cached GPU scratch, arena-pool backing beyond nominal payload, and a safety
margin; do not include pinned host RAM or profiling-tool overhead. Do not deduct
allocations already charged by engine memory profiling a second time without
attributing which allocations overlap.

A bounded A100 80 GB calibration measured approximately 430 MiB of peak GPU
scratch per process and up to 35 MiB of arena-pool slack with high-entropy 4K
baseline/progressive JPEGs, two arenas, and forced hybrid fallback. A 640 MiB
workspace allowance retains approximately 175 MiB beyond those measurements;
the unchanged context/runtime allowance is separate. With that explicit
override, the total owner reservation is 2.177 GiB, independent of API count.
These measurements justify an opt-in allowance for the measured
stack, not a universal reduction of the default or a bound for other inputs,
GPU/runtime versions, or allocator behavior.

Startup logs JPEG warmup success, the effective batch cap, and configured
HW/GPU/hybrid backends. HW JPEG availability remains unverified and actual
backend selection is unobservable through the supported decode API. GPU/hybrid
fallback is permitted; warmup success does not establish that either hardware
or fallback was selected. No additional hardware-only decoder or private
library probe is used. To make the hardware engine available
in a container, include `video` in `NVIDIA_DRIVER_CAPABILITIES` alongside
`compute,utility`. Other configured nvImageCodec backends may still decode when
the hardware route is unavailable.

A systemic decoder failure is fail-closed and makes `/health` return HTTP 503
even if the language-model engine remains alive. Restart the serving group
and its supervised owner; the decoder does not attempt to recover a corrupted CUDA
context. An individual JPEG decode rejection does not make the service unhealthy.

A bounded four-API comparison on H100 80 GB used Qwen3-VL-2B-Instruct-FP8
with BF16 compute, 4K JPEG inputs capped at 589824 processor pixels, 16 output
tokens, disabled caches, normal compilation/CUDA graphs, and CUDA MPS in both
lanes. Each lane had the same net 4 GiB KV cache (37440 tokens), four renderer
workers per API, and four codec threads per decoder. The historical per-API
decoder baseline used its default cap of four per API; the standard single
owner used the global default cap of 20.

| Architecture | Request concurrency | TTFT p50 / p95 (ms) | Completed requests/s, median (range) |
| --- | --- | --- | --- |
| Historical per-API decoders | 1 | 78.29 / 91.80 | 8.37 (8.35–8.40) |
| Standard single owner | 1 | 79.73 / 95.26 | 8.23 (8.23–8.26) |
| Historical per-API decoders | 20 | 273.57 / 333.95 | 49.99 (49.27–53.65) |
| Standard single owner | 20 | 278.06 / 333.06 | 50.65 (50.25–52.33) |

All APIs were individually warmed before measurement. TTFT percentiles aggregate
three repeats; each repeat measured 32 requests at concurrency one or 80 at
concurrency 20. The single owner incurred a small concurrency-one latency cost;
loaded throughput ranges overlap. This ordered, modest comparison does not
establish performance equivalence or maximum throughput. Observed single-owner
decode batches reached eight images, below the configured cap of 20; neither a
binding-cap benefit nor hardware-engine saturation was established.

Total GPU memory peaks sampled every 100 ms fell from 12.54 to 12.09 GiB at
concurrency one and from 15.31 to 14.29 GiB at concurrency 20. These physical
reductions (approximately 0.45 and 1.01 GiB) are distinct from the 6.56 GiB
decrease in nominal frontend reservation: the latter increases potential
KV-cache allowance, not measured physical savings. MPS limits per-process
physical-memory attribution. These results compare nvImageCodec ownership
architectures, not the default Pillow backend, and are specific to the measured
GPU, runtime, and workload.

### Video Inputs

Instead of `image_url`, you can pass a video file via `video_url`. Here is a simple example using [LLaVA-OneVision](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf).

First, launch the OpenAI-compatible server:

```bash
vllm serve llava-hf/llava-onevision-qwen2-0.5b-ov-hf --runner generate --max-model-len 8192
```

Then, you can use the OpenAI client as follows:

??? code

    ```python
    from openai import OpenAI

    openai_api_key = "EMPTY"
    openai_api_base = "http://localhost:8000/v1"

    client = OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )

    video_url = "https://huggingface.co/datasets/raushan-testing-hf/videos-test/resolve/main/sample_demo_1.mp4"

    ## Use video url in the payload
    chat_completion_from_url = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What's in this video?",
                    },
                    {
                        "type": "video_url",
                        "video_url": {"url": video_url},
                        "uuid": video_url,  # Optional
                    },
                ],
            }
        ],
        model=model,
        max_completion_tokens=64,
    )

    result = chat_completion_from_url.choices[0].message.content
    print("Chat completion output from image url:", result)
    ```

Full example: [examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py](../../examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py)

!!! note
    By default, the timeout for fetching videos through HTTP URL is `30` seconds.
    You can override this by setting the environment variable:

    ```bash
    export VLLM_VIDEO_FETCH_TIMEOUT=<timeout>
    ```

#### Video Decoding Backend

vLLM decodes video bytes into frames using a selectable decoding backend. Four
backends are supported:

| Backend | Device | Description |
| --- | --- | --- |
| `opencv` (default) | CPU | OpenCV-based decoder |
| `torchcodec` | CPU | TorchCodec (PyTorch-native) decoder |
| `pynvvideocodec` | GPU | NVIDIA PyNvVideoCodec decoder |
| `deepstream` | GPU | NVIDIA DeepStream decoder |

The two CPU backends are ultimately backed by FFmpeg. `torchcodec` lets you
choose which FFmpeg version is used while `opencv` relies on whichever
FFmpeg build it was linked against.

Select the backend by passing the `backend` parameter via `--media-io-kwargs`:

```bash
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct \
  --media-io-kwargs '{"video": {"backend": "torchcodec"}}'
```

**TorchCodec-specific parameters:**

The following parameters only apply to the `torchcodec` backend:

- `num_ffmpeg_threads`: Number of FFmpeg decoding threads. `0` (default) relies
  on the FFmpeg default, which is `min(cpu_count + 1, 16)`. This allows you to
  control thread over-subscription.
- `seek_mode`: Seek mode for the decoder. `"exact"` (default) guarantees
  frame-accurate sampling by scanning the file when the decoder is created.
  `"approximate"` skips that scan for faster decoder creation, at the cost of
  relying on the file's metadata (which may yield less accurate seeking).

```bash
# Example: TorchCodec with approximate seek mode and 4 FFmpeg threads
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct \
  --media-io-kwargs '{"video": {"backend": "torchcodec", "seek_mode": "approximate", "num_ffmpeg_threads": 4}}'
```

**PyNvVideoCodec-specific parameters:**

- `hw_decoders`: Maximum number of concurrent hardware decoders retained by
  each API server process. By default, vLLM queries the GPU's NVDEC engine
  count at startup and divides it among the API servers, rounded up and at
  least 1 per server; for example, 4 per server on an H100 (7 engines) with 2
  API servers. Set a positive integer to override it. Because vLLM reserves GPU
  memory for these decoders at startup, this value cannot be overridden per
  request.
- `keyframe_sampling`: Unset by default, which keeps uniform sampling. Set it
  to `"nearest"` to replace each uniform frame position with the closest
  keyframe, keeping distinct frames in chronological order; if a video has too
  few keyframes, it falls back to uniform positions for that video.
- `max_width`, `max_height`: Largest video dimensions accepted, in either
  orientation. They default to 1920×1080, which also accepts portrait
  1080×1920 videos. **Larger videos are rejected unless you set both**, for
  example to 3840 and 2160 for 4K. At startup, vLLM reserves GPU memory for
  these dimensions out of the KV cache: 1.8 GiB per API server, plus 128 MiB
  and 129 bytes per pixel of `max_width × max_height` for each hardware decoder
  (`hw_decoders`). That is 383 MiB per hardware decoder at 1920×1080 and
  1.1 GiB at 3840×2160.

```bash
# Example: use 4 hardware decoders in each API server
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct \
  --media-io-kwargs '{"video": {"backend": "pynvvideocodec", "hw_decoders": 4}}'
```

Each API server also preprocesses its decoded videos (for example, resizing
frames), one request at a time with `OMP_NUM_THREADS` PyTorch threads (1 if
unset). If preprocessing rather than decoding limits throughput, increase
`--api-server-count` or `OMP_NUM_THREADS`.

To sample the keyframes nearest to the uniform frame positions:

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --media-io-kwargs '{"video": {"backend": "pynvvideocodec", "keyframe_sampling": "nearest"}}' \
  --mm-ipc-gpu-memory-gb 1
```

#### Video Frame Recovery

For improved robustness when processing potentially corrupted or truncated video files, vLLM supports optional frame recovery using a dynamic window forward-scan approach. When enabled, if a target frame fails to load during sequential reading, the next successfully grabbed frame (before the next target frame) will be used in its place.

To enable video frame recovery, pass the `frame_recovery` parameter via `--media-io-kwargs`:

```bash
# Example: Enable frame recovery
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct \
  --media-io-kwargs '{"video": {"frame_recovery": true}}'
```

**Parameters:**

- `frame_recovery`: Boolean flag to enable forward-scan recovery. When `true`, failed frames are recovered using the next available frame within the dynamic window (up to the next target frame). Default is `false`.

**How it works:**

1. The system reads frames sequentially
2. If a target frame fails to grab, it's marked as "failed"
3. The next successfully grabbed frame (before reaching the next target) is used to recover the failed frame
4. This approach handles both mid-video corruption and end-of-video truncation

Works with common video formats like MP4 when using OpenCV backends.

#### GPU Video Decoding with PyNvVideoCodec (NVDEC)

The `pynvvideocodec` backend uses NVIDIA NVDEC to decode the sampled video
frames on the GPU before copying them into host memory for multimodal
preprocessing. For workloads with large videos and relatively light inference,
such as video tagging, this can alleviate bottlenecks in CPU-based video
decoders.

!!! tip
    [CUDA Multi-Process Service (MPS)](https://docs.nvidia.com/deploy/mps/quick-start.html)
    is recommended for the best performance with this backend, but not
    required. Video decoding runs in the API server processes while model
    serving runs in the engine process, so multiple CUDA processes share the
    same GPU; MPS lets them run on it concurrently instead of time-slicing.
    To use it, start MPS before starting vLLM.

You must also set a positive `--mm-ipc-gpu-memory-gb` value to reserve VRAM for
video decoding. vLLM carves this budget out of the memory available to the KV
cache and uses it to bound concurrent frontend decode allocations. If the
budget is exhausted, decode work waits instead of consuming the engine's VRAM
headroom and potentially causing an out-of-memory error while serving requests.

Select the backend with an environment variable and specify a workload-appropriate
VRAM budget. For example, to reserve 1 GiB:

```bash
export VLLM_VIDEO_LOADER_BACKEND=pynvvideocodec
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct \
  --mm-ipc-gpu-memory-gb 1
```

Alternatively, select it with `--media-io-kwargs`:

```bash
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct \
  --media-io-kwargs '{"video": {"backend": "pynvvideocodec"}}' \
  --mm-ipc-gpu-memory-gb 1
```

Choose a budget large enough for the largest sampled video that a single API
server process must decode. When using multiple API server processes, vLLM
divides the configured budget evenly among them.

For streaming video sources, use the DeepStream backend instead.

#### Experimental Nemotron frontend CUDA IPC

`--frontend-cuda-ipc` moves CV-CUDA resizing into the process that decodes the
media. The colocated engine reads the resized CUDA allocation on the same GPU
and still performs model-specific normalization. Decoded pixels do not travel
through host memory. PyNvVideoCodec still receives compressed video bytes from
the host, and uses its in-memory decoder source rather than a temporary MP4.

Use a local Python API server, one CUDA GPU, a Nemotron 3 Nano Omni or
Nemotron 3.5 Super VL checkpoint with GPU normalization, and the `cvcuda`
extra. Disable both prefix and multimodal processor caches and choose one of
the following media configurations for the deployment:

| Media | `--media-io-kwargs` | `--limit-mm-per-prompt` |
| --- | --- | --- |
| JPEG | `'{"image":{"backend":"nvimagecodec"}}'` | `'{"image":1,"video":0,"audio":0}'` |
| Video | `'{"video":{"backend":"pynvvideocodec"}}'` | `'{"image":0,"video":1,"audio":0}'` |

For example, to serve JPEG requests:

```bash
VLLM_USE_RUST_FRONTEND=0 vllm serve "$MODEL" --api-server-count 4 \
  --frontend-cuda-ipc --mm-device-do-normalize \
  --mm-processor-kwargs '{"device_resize":true}' --mm-ipc-gpu-memory-gb 2 \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --media-io-kwargs '{"image":{"backend":"nvimagecodec"}}' \
  --limit-mm-per-prompt '{"image":1,"video":0,"audio":0}'
```

Keep all frontend and engine processes in the same container and trust domain.
The CUDA IPC transport uses a server-owned local socket directory; it is not a
client-upload or cross-host transport. A request can fail temporarily if all
IPC memory is in use. If a consumer disconnects after importing GPU memory,
restart the serving process group. To compare with CV-CUDA resizing in the
engine, omit `--frontend-cuda-ipc` and leave the rest of the configuration
unchanged.

##### Experimental parallel NVDEC for frontend IPC

For frontend CUDA IPC with PyNvVideoCodec, add `"parallel_decode":true` to
the `video` object in `--media-io-kwargs`. The default is serial per video.
Parallel decoding uses up to as many chunks as the GPU has physical NVDEC
engines, cutting only between sampled GOPs. It balances estimated decode work
and writes the original sampled frames to ordered slices of one CUDA output.
Sources without usable split points, or with repeated sample indices, use one
chunk.

The local and shared submission queues prioritize the oldest video among
ready work, using its arrival at the video decoder. They do not interrupt
decodes already in progress or idle while older work is not ready. By default,
each API process can use all NVDEC engines and the shared submission limit is
the engine count. Set `hw_decoders` to limit slots per process, or
`decode_submission_slots` to change the shared limit independently of the
physical chunk ceiling (e.g. `12` for the GB300 benchmark with seven NVDECs).
These are startup-only settings. Requests wait for GPU memory before entering
the chunk queue; raise `--mm-ipc-gpu-memory-gb` if the workspace does not fit.

##### Experimental HEVC seek for certified local files

An opt-in PyNvVideoCodec extension can skip non-reference HEVC pictures
strictly before the requested seek position. This requires Linux, a patched
PyNvVideoCodec 3.0.0 build, and an offline proof for each trusted local video.
The launcher verifies and seals the certified files before serving. An `hev1`
file without a usable proof keeps the ordinary decoder path. Do not use proof
manifests supplied by API clients, and keep the experimental flags off on
servers that accept untrusted media.

The native patches, certification scripts, launcher command, and GB300
validation are in `benchmarks/multimodal_frontend/hevc_trail_n/`.

#### GPU Video Decoding with DeepStream (NVDEC)

By default vLLM decodes video on the CPU. On NVIDIA GPUs you can instead decode
directly on the hardware video engine (NVDEC) with the DeepStream backend, which
keeps decoding off the CPU and can significantly increase video throughput. It
is the recommended GPU backend for streaming video sources.

Install the backend (Linux x86-64 only):

```bash
pip install vllm[deepstream]
```

The pip wheel bundles the DeepStream libraries but still relies on a few system
packages that pip cannot install. On Ubuntu:

```bash
apt-get install -y \
  gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad gstreamer1.0-libav \
  python3-gi python3-gst-1.0 libv4l-0 cuda-libraries-13-0
```

Select the backend either with an environment variable:

```bash
export VLLM_VIDEO_LOADER_BACKEND=deepstream
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct
```

or per request via `--media-io-kwargs`:

```bash
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct \
  --media-io-kwargs '{"video": {"backend": "deepstream"}}'
```

**Parameters:**

- `pool_size`: Number of GPU decode workers in the process-wide decode pool
  (clamped to `[1, 16]`). When unset it defaults to
  `VLLM_MEDIA_LOADING_THREAD_COUNT` (default `8`). The pool is a singleton, so
  the first request's value wins.

```bash
# Example: 12 decode workers
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct \
  --media-io-kwargs '{"video": {"backend": "deepstream", "pool_size": 12}}'
```

#### Pre-extracted Frame Sequences with `media_io_kwargs`

When you extract video frames on the client side and send them as `video/jpeg` (base64-concatenated JPEG frames), you can preserve the original video metadata by using `media_io_kwargs` in your request. This enables more accurate video understanding by preserving temporal information that would otherwise be lost during client-side frame extraction.

!!! warning
    Per-request `media_io_kwargs` (and `mm_processor_kwargs`) are rejected by
    default because they let a client change media loading and preprocessing
    resource usage. Start the server with `--trust-request-mm-kwargs` only when
    your API clients are trusted; see
    [Per-request multimodal arguments](../usage/security.md#per-request-multimodal-arguments).

**Supported Parameters:**

| Parameter | Type | Description |
| --------- | ---- | ----------- |
| `fps` | float | Frame rate of the original video |
| `frames_indices` | list[int] | Indices of the actually sampled frames |
| `total_num_frames` | int | Total frame count of the original video |
| `duration` | float | Duration of the original video in seconds |
| `do_sample_frames` | bool | Whether to perform frame sampling |

??? code

    ```python
    from openai import OpenAI

    client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

    # Client-side frame extraction
    frames = extract_frames(video_path, num_frames=32)
    frames_b64 = ",".join([encode_image(f) for f in frames])
    video_url = f"data:video/jpeg;base64,{frames_b64}"

    # Pass video metadata via media_io_kwargs (server started with --trust-request-mm-kwargs)
    response = client.chat.completions.create(
        model="your-multimodal-model",
        messages=[{
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": video_url}},
                {"type": "text", "text": "Describe what happens in this video."}
            ]
        }],
        extra_body={
            "media_io_kwargs": {
                "video": {
                    "fps": 30.0,
                    "frames_indices": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90,
                                       100, 110, 120, 130, 140, 150, 160, 170,
                                       180, 190, 200, 210, 220, 230, 240, 250,
                                       260, 270, 280, 290, 300, 310],
                    "total_num_frames": 900,
                    "duration": 30.0,
                }
            }
        },
    )

    print(response.choices[0].message.content)
    ```

**Why use `media_io_kwargs`?**

When extracting frames client-side, the server loses important context about the original video:

- **Temporal information**: Which frames were sampled and their positions in the original timeline
- **Video duration**: How long the original video was
- **Frame rate**: The original playback speed

By passing this metadata, the model can better understand the temporal distribution of the sampled frames and whether important moments might have been skipped.

#### Custom RGBA Background Color

To use a custom background color for images with transparency, pass the `rgba_background_color` parameter via `--media-io-kwargs`:

```bash
# Example: Black background for dark theme
vllm serve llava-hf/llava-1.5-7b-hf \
  --media-io-kwargs '{"image": {"rgba_background_color": [0, 0, 0]}}'

# Example: Custom gray background
vllm serve llava-hf/llava-1.5-7b-hf \
  --media-io-kwargs '{"image": {"rgba_background_color": [128, 128, 128]}}'
```

#### Image Decoding Backend

vLLM decodes image bytes with one of these backends:

| Backend | Description |
| --- | --- |
| `pil` (default) | Pillow, returns PIL images |
| `torchcodec` | TorchCodec for eligible JPEG, PNG, and WebP images, returning CHW `uint8` tensors. Other supported images use Pillow. |

Both backends use the same image format allowlist. AVIF, BLP, and ICO images
are rejected before decoding.

```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --media-io-kwargs '{"image": {"image_backend": "torchcodec"}}'
```

The `torchcodec` backend decodes faster than Pillow, and the HF image
processor receives a tensor directly, skipping its PIL-to-tensor conversion.
The pixel values are identical to the `pil` backend.
Images with transparency, CMYK or 16-bit images, animated images and
`image_mode` values other than `RGB` are decoded with Pillow.

!!! note
    The `torchcodec` backend requires torchcodec >= 0.16 and falls back to
    Pillow when it is unavailable. Some processors only accept PIL images
    (e.g. Kimi-K2.5 and Kimi-K3) and do not support this backend yet.

### Audio Inputs

Audio input is supported according to [OpenAI Audio API](https://platform.openai.com/docs/guides/audio?audio-generation-quickstart-example=audio-in).
Here is a simple example using Ultravox-v0.5-1B.

First, launch the OpenAI-compatible server:

```bash
vllm serve fixie-ai/ultravox-v0_5-llama-3_2-1b
```

Then, you can use the OpenAI client as follows:

??? code

    ```python
    import base64
    import requests
    from openai import OpenAI
    from vllm.assets.audio import AudioAsset

    def encode_base64_content_from_url(content_url: str) -> str:
        """Encode a content retrieved from a remote url to base64 format."""

        with requests.get(content_url) as response:
            response.raise_for_status()
            result = base64.b64encode(response.content).decode('utf-8')

        return result

    openai_api_key = "EMPTY"
    openai_api_base = "http://localhost:8000/v1"

    client = OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )

    # Any format supported by soundfile/PyAV is supported
    audio_url = AudioAsset("winning_call").url
    audio_base64 = encode_base64_content_from_url(audio_url)

    chat_completion_from_base64 = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What's in this audio?",
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": audio_base64,
                            "format": "wav",
                        },
                        "uuid": audio_url,  # Optional
                    },
                ],
            },
        ],
        model=model,
        max_completion_tokens=64,
    )

    result = chat_completion_from_base64.choices[0].message.content
    print("Chat completion output from input audio:", result)
    ```

Alternatively, you can pass `audio_url`, which is the audio counterpart of `image_url` for image input:

??? code

    ```python
    chat_completion_from_url = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What's in this audio?",
                    },
                    {
                        "type": "audio_url",
                        "audio_url": {"url": audio_url},
                        "uuid": audio_url,  # Optional
                    },
                ],
            }
        ],
        model=model,
        max_completion_tokens=64,
    )

    result = chat_completion_from_url.choices[0].message.content
    print("Chat completion output from audio url:", result)
    ```

Full example: [examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py](../../examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py)

!!! note
    By default, the timeout for fetching audios through HTTP URL is `10` seconds.
    You can override this by setting the environment variable:

    ```bash
    export VLLM_AUDIO_FETCH_TIMEOUT=<timeout>
    ```

#### Audio Decoding Backend

vLLM decodes audio bytes into waveforms using a selectable decoding backend:

| Backend | Description |
| --- | --- |
| `auto` (default) | torchcodec, falling back to soundfile, then PyAV |
| `soundfile` | libsndfile only, no fallback |
| `pyav` | PyAV (FFmpeg) only, no fallback |
| `torchcodec` | TorchCodec (PyTorch-native) only, no fallback |

Select the backend per server via `--media-io-kwargs`:

```bash
vllm serve mistralai/Voxtral-Mini-3B-2507 \
  --media-io-kwargs '{"audio": {"audio_backend": "soundfile"}}'
```

!!! tip
    `pyav` drives FFmpeg through a per-frame Python generator, so under
    concurrency the Python/C crossings contend on the GIL. `torchcodec`
    decodes each stream in a single call that releases the GIL for its whole
    duration, which is why `auto` prefers it when many requests decode audio
    concurrently, such as when audio tracks are extracted from video.
    vLLM normalizes codec padding on this path (e.g. it trims trailing Vorbis
    padding that older system FFmpeg versions (< 5.0) fail to trim), so the
    decoded waveform matches the soundfile reference length.

!!! note
    `torchcodec` ships as a requirement on CUDA, CPU and XPU builds. On other
    platforms (e.g. ROCm, TPU) `auto` falls back to the soundfile → PyAV
    chain unless you install it manually. torchcodec also links against a
    system FFmpeg installation; if FFmpeg is missing, `auto` falls back the
    same way.

### Embedding Inputs

To input pre-computed embeddings belonging to a data type (i.e. image, video, or audio) directly to the language model,
pass a tensor of shape `(..., hidden_size of LM)` for each item to the corresponding field of the multi-modal dictionary.

!!! important
    Unlike offline inference, the embeddings for each item must be passed separately
    in order for placeholder tokens to be applied correctly by the chat template.

You must enable this feature via the `--enable-mm-embeds` flag in `vllm serve`.
To reject embeddings of a single modality, set `"allow_embeds": false` for it in `--limit-mm-per-prompt`,
e.g. `--limit-mm-per-prompt '{"video": {"count": 0, "allow_embeds": false}}'`.

!!! warning
    The vLLM engine may crash if incorrect shape of embeddings is passed.
    Only enable this flag for trusted users!

Embedding payloads that cannot be decoded in a supported format are rejected
as client input errors with HTTP status 400. Memory exhaustion while loading an
otherwise valid payload remains a server error.

NumPy image and video embeddings serialized as `.npy` data are accepted in either native or non-native byte order. The embedding readers convert non-native arrays to native byte order while preserving their numeric values and element precision. For example, `numpy2base64` from `vllm.utils.serial_utils` can encode a big-endian floating-point NumPy array for the image or video embedding fields. The array must still have the shape required by the model; object arrays are not supported.

#### Image Embedding Inputs

For image embeddings, you can pass the base64-encoded tensor to the `image_embeds` field.
The following example demonstrates how to pass image embeddings to the OpenAI server:

??? code

    ```python
    from vllm.utils.serial_utils import tensor2base64

    client = OpenAI(
        # defaults to os.environ.get("OPENAI_API_KEY")
        api_key=openai_api_key,
        base_url=openai_api_base,
    )

    # Basic usage - this is equivalent to the LLaVA example for offline inference
    model = "llava-hf/llava-1.5-7b-hf"
    embeds = {
        "type": "image_embeds",
        "image_embeds": tensor2base64(torch.load(...)),  # Shape: (image_feature_size, hidden_size)
        "uuid": image_url,  # Optional
    }


    # Additional examples for models that require extra fields
    model = "Qwen/Qwen2-VL-2B-Instruct"
    embeds = {
        "type": "image_embeds",
        "image_embeds": {
            "image_embeds": tensor2base64(torch.load(...)),  # Shape: (image_feature_size, hidden_size)
            "image_grid_thw": tensor2base64(torch.load(...)),  # Shape: (3,)
        },
        "uuid": image_url,  # Optional
    }

    model = "openbmb/MiniCPM-V-2_6"
    embeds = {
        "type": "image_embeds",
        "image_embeds": {
            "image_embeds": tensor2base64(torch.load(...)),  # Shape: (num_slices, hidden_size)
            "image_sizes": tensor2base64(torch.load(...)),  # Shape: (2,)
        },
        "uuid": image_url,  # Optional
    }

    # Single image input
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What's in this image?",
                    },
                    embeds,
                ],
            },
        ],
        model=model,
    )

    # Multi image input
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What's in this image?",
                    },
                    embeds,
                    embeds,
                ],
            },
        ],
        model=model,
    )

    # Multi image input (interleaved)
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant.",
            },
            {
                "role": "user",
                "content": [
                    embeds,
                    {
                        "type": "text",
                        "text": "What's in this image?",
                    },
                    embeds,
                ],
            },
        ],
        model=model,
    )
    ```

### Cached Inputs

Just like with offline inference, you can skip sending media if you expect cache hits with provided UUIDs. You can do so by sending media like this:

??? code

    ```python
        # Image/video/audio URL:
        {
            "type": "image_url",
            "image_url": None,
            "uuid": image_uuid,
        },

        # image_embeds
        {
            "type": "image_embeds",
            "image_embeds": None,
            "uuid": image_uuid,
        },

        # input_audio:
        {
            "type": "input_audio",
            "input_audio": None,
            "uuid": audio_uuid,
        },

        # PIL Image:
        {
            "type": "image_pil",
            "image_pil": None,
            "uuid": image_uuid,
        },

        # video_url:
        {
            "type": "video_url",
            "video_url": {},
            "uuid": video_uuid,
        },

    ```
