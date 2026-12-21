# Nemotron frontend CUDA IPC: single-request TTFT

Compare worker CV-CUDA and frontend CV-CUDA with direct CUDA IPC. The decoded
pixel path changes; the model snapshot, requests, sampling, and engine settings
do not. This is a latency benchmark, not a dataset accuracy or throughput test.

## Runtime

Use one Arm64 Grace GB300 with no competing GPU processes. Reserve 34
GPU-local physical Grace cores for the container and two distinct GPU-local
cores for the client (`36–69` and `70–71` on the measured host). Verify the
container cpuset, set those cores to the `performance` governor for the run,
and restore their previous governors afterward. Start private CUDA MPS inside
the container. Expose the video driver capability as well as compute and
utility. Keep compression, architecture, model settings, and KV/graph settings
the same between arms. Do not serve the arms concurrently on the same GPU.

The Arm64 runtime pins are Python 3.14.10, PyTorch 2.14.0+cu130, Transformers
5.27.0, `cvcuda-cu13==0.19.0`, `nvidia-nvimgcodec-cu13[nvjpeg]==0.9.0.20`, and
`PyNvVideoCodec==3.0.0`. The starting container is
`vllm/vllm-openai@sha256:206f242402932fa9b6d1a9f8887a52f0ff591c9764ed6f06177ff211d8b5f02a`.
Install the PR checkout using the
[editable precompiled build](../../docs/getting_started/installation/gpu.cuda.inc.md#use-an-existing-pytorch-installation),
with `VLLM_USE_PRECOMPILED=1` and
`VLLM_PRECOMPILED_WHEEL_COMMIT=82ff36623d62340cf534b4618781bd98492c0536`, or build
the checkout against the same Torch and CUDA runtime. Import the checkout and
its compiled and generated dependencies before launching. A stock wheel alone
does not include this experiment. Record the checkout SHA and dependency versions.

Use local copies of these NVFP4 snapshots:

| Model ID | Revision |
| --- | --- |
| `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4` | `16993199e436da4ba75ddc410855f87e0d996ee6` |
| `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | `ae1368329b1fc76b71534c5d04b87b35d9cc6e15` |

## Corpora

Install Pillow 12.0.0, PyArrow 22.0.0, and `regex` in a separate preparation
environment. The replay client needs only Python 3.11 or newer on the host.
Do not redistribute the media or source parquet files.

- Image: retrieve both test parquet shards of `standard (10 options)` from
  `MMMU/MMMU_Pro` at `0d7426df4ccb3d8704a992fe6850abee7c262127`, and put them in
  `image-data/`. Build one native resolution corpus and two fixed canvases.
- Video: download `test.parquet` from `MME-Benchmarks/Video-MME-v2` at
  `6e4bebb03202e1ddbf3d37703e560e51c5aa2d64` into `video/`. Use `--list-videos`
  to list the needed files and extract just those MP4s from the dataset's
  `videos/*.zip` archives into `video/vmme2-videos/`. The first replay item is
  warmup; the next 24 are measured. No transcode or remux is applied.

```bash
bench=benchmarks/multimodal_frontend
.venv/bin/python "$bench/build_image_corpus.py" image-data native
.venv/bin/python "$bench/resize_image_corpus.py" image-data native image-4k --resolution 4k
.venv/bin/python "$bench/resize_image_corpus.py" image-data native image-1080p --resolution 1080p
.venv/bin/python "$bench/build_video_manifest.py" video --list-videos
.venv/bin/python "$bench/build_video_manifest.py" video
```

Expected manifest SHA-256 values:

| Corpus | SHA-256 |
| --- | --- |
| Native MMMU-Pro JPEG | `c385d31dc156558f4b050de4f8b63229753e1e596d9216d82d4464d09276d4ae` |
| 4K JPEG | `41a58ce63c517fcae6b9b44715fc904f13bf4500d73b5ad59e113a4f9526fe8d` |
| 1080p JPEG | `3e8c46dab74aa10dfee38c9a2d830e10dad0ffba695d198d308021f7b27acb05` |
| Video-MME-v2 | `63f58ead02b2af432d9714ad7a34938a9168d7913b1042f413d678e4c950610b` |

## Serve and measure

Mount the selected dataset at `/corpus` and only allow local media from that
directory. Use a clean single-tenant runtime for each arm. For JPEG, set
`ARM_FLAGS=()` for worker CV-CUDA or `ARM_FLAGS=(--frontend-cuda-ipc)` for direct
CUDA IPC, then launch:

```bash
export VLLM_USE_RUST_FRONTEND=0 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
export VLLM_ENGINE_READY_TIMEOUT_S=1080
export VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB=4096 VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB=4096
vllm serve "$MODEL_SNAPSHOT" --served-model-name nemotron --trust-remote-code \
  --host 127.0.0.1 --port 18749 --tensor-parallel-size 1 --api-server-count 4 \
  --gpu-memory-utilization 0.80 --max-model-len 65536 --max-num-seqs 128 \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --allowed-local-media-path /corpus --reasoning-parser nemotron_v3 \
  --mamba-ssm-cache-dtype float32 --mm-device-do-normalize \
  --mm-processor-kwargs '{"device_resize":true}' --mm-ipc-gpu-memory-gb 2 \
  --limit-mm-per-prompt '{"image":1,"video":0,"audio":0}' \
  --media-io-kwargs '{"image":{"backend":"nvimagecodec"}}' \
  "${ARM_FLAGS[@]}"
```

For video, replace the JPEG memory budget, media limits and loader options with
the following, leaving `device_resize`, device normalization and `ARM_FLAGS`
unchanged. Set `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=805306368` for both video
arms: 128 RGB frames at 1920×1080 require 796,262,400 decoded bytes, above the
default request limit. The compressed download limit above is separate.

```bash
--mm-ipc-gpu-memory-gb 16 --video-pruning-rate 0.5 \
--limit-mm-per-prompt '{"image":0,"video":1,"audio":0}' \
--media-io-kwargs '{"video":{"fps":2,"num_frames":128,"backend":"pynvvideocodec","hw_decoders":4,"max_width":1920,"max_height":1920}}'
```

After `/health` returns 200, run the replay on the host that sees the four
API processes and host-network sockets. The replay uses read-only `sudo -n ss`
to attribute warmups to the process owning each accepted connection. It paces
repeated discoveries of the same worker and fails if it cannot find another
worker within two minutes. It does not time socket attribution or warmup.

```bash
taskset -c 70-71 .venv/bin/python "$bench/replay.py" "$MANIFEST" "$ARM.jsonl" \
  --model nemotron --port 18749 --api-workers 4 --laps 3
.venv/bin/python "$bench/compare.py" worker.jsonl frontend.jsonl
```

Use one lap for video. The client sends one request at a time with one greedy
completion token and records time until the first token ID in the SSE stream.
Compare all measured rows and require matching request hashes, order, prompt
token counts, and first token IDs. A one-token match is not a full model eval.
Save raw results and configuration receipts. If frontend is slower, retain the
samples and investigate before using that row as evidence of a speedup.

To run a CPU reference with the same server settings and 34-core lane, leave
`ARM_FLAGS` empty, remove `--mm-ipc-gpu-memory-gb` and `device_resize`, and use
`--no-mm-device-do-normalize`. Use Pillow/PIL for JPEG and OpenCV for video:

```bash
# JPEG
--media-io-kwargs '{"image":{"backend":"pillow","image_backend":"pil"}}'
# Video
--media-io-kwargs '{"video":{"fps":2,"num_frames":128,"backend":"opencv"}}'
```

Use the same replay for the CPU reference; `compare.py --cpu cpu.jsonl`
accepts a single CPU lap in matching order. Use `--historical-cpu cpu.jsonl`
for a baseline from a different build: this requires the same request IDs
and prompt-token lengths, reports missing or differing CPU output tokens,
and still requires exact parity between the two GPU arms. Only reuse an
earlier CPU run when the model, input bytes, prompts, and CPU lane constraints
are verified. The incremental reduction in percentage points is
`100 * (worker_mean_ms - frontend_mean_ms) / cpu_mean_ms`.

## Separate output parity check

Repeat the replay against both GPU arms with `--laps 1 --max-completion-tokens 32`
and use `compare.py worker-output.jsonl frontend-output.jsonl --parity-only` to
compare full greedy token sequences. Use a separate output file from each TTFT
run; longer generations are not included in the latency table. This is an
end-to-end equivalence check on the sampled corpus, not a dataset accuracy score.
