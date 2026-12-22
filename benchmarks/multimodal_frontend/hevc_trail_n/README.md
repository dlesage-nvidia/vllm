# Guarded HEVC seek on GB300

This experiment stacks on the seven-way NVDEC, oldest-video-first configuration
in PR #18 (`1219a0a15c92126850fb0ca30cb9567587c27da5`, called MD here). It is
opt-in, Linux-only, and limited to trusted local files. It is not a replacement
for the default PyNvVideoCodec path. The certified handoff does not apply to
remote URLs, data URLs, or unproven `hev1` files. The native skip flag also
enables an independently guarded `hvc1` route. Keep both flags off on servers
that accept untrusted media.

## Codec build and input preparation

Obtain PyNvVideoCodec 3.0.0 source from NVIDIA. Apply the three patches in
[`native/`](native/) in numeric order to a pristine source tree. The original
build was AArch64 with CUDA 13, SM103, DLPack 0.8, pybind11 2.13.6, and NVTX 3.1.0.
Build and install the patched extension for the server's Python ABI using the
package's build procedure. The patches are source changes only; no SDK binaries
are bundled. Verify that the imported `PyNvVideoCodec` is the patched package.

From the directory containing `PyNvVideoCodec_3.0.0`, run the native guard test:

```bash
g++ -std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined -I. \
    "$TR/native/test_guard.cpp" -o test_guard
./test_guard
```

Use Python 3.11+ and PyArrow 22.0.0 for corpus preparation. Use the model
snapshot, Video-MME-v2 revision, and corpus layout from the
[frontend benchmark](../README.md). Set `TR` to the absolute path of this
directory. For C32 extract all 24 clips listed in `reasoning-videos.sha256`,
not just the subset printed by `build_video_manifest.py --list-videos`.
Verify the clip bytes and rebuild the request manifests. The C1 manifest hash
should be `63f58ead02b2af432d9714ad7a34938a9168d7913b1042f413d678e4c950610b`.
The rebuilt C32 index omits annotations that the client does not use; compare
request hashes (`request_sha256`) to `results/tr-c32.tsv`, not index file hashes.

```bash
cd /corpus
sha256sum --strict -c "$TR/reasoning-videos.sha256"
export PYTHONPATH="$TR/..${PYTHONPATH:+:$PYTHONPATH}"
python "$TR/../build_video_manifest.py" .
python "$TR/build_reasoning_index.py" test.parquet reasoning-index.jsonl
python "$TR/proof/certify_hev1.py" vmme2-videos/*.mp4 > proofs.jsonl
```

Certification uses `ffprobe` and inspects the sample table and all HEVC samples.
It requires a nonfragmented single-description track, one temporal layer, and a
fixed validated VPS/SPS/PPS chain. Repeated in-band sets must be byte-identical.
Use a Linux Python build that exposes `os.memfd_create` and the
`fcntl.F_ADD_SEALS` and `fcntl.F_GET_SEALS` constants for certification and
serving; not all prebuilt Python distributions expose them.
The launcher verifies the file digest once, then seals those bytes in a Linux
memory-backed file. Budget up to 4 GiB of host memory for the sealed snapshots,
separate from the 16 GiB GPU IPC setting. Do not accept proof manifests from API
clients or manually set `VLLM_PYNVVC_HEVC_SNAPSHOTS`.

## Serving and replay

Use one GB300 in Grace performance mode, seven NVDECs, CUDA MPS, server cores
`36–69`, and client cores `70–71`. Use the [frontend runtime setup](../README.md)
and keep the model revision, media budget, cache settings, affinity, and API
server count fixed across arms. Run the following from the vLLM checkout with
`MODEL_SNAPSHOT`, `PORT`, and `TR` set in the serving environment:

```bash
export VLLM_USE_RUST_FRONTEND=0 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_ENGINE_READY_TIMEOUT_S=1080 VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=805306368
export VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB=4096 VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB=4096
export NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
export PYNVVC_HEVC_CERTIFIED_HEV1=1 PYNVVC_HEVC_TRAIL_N_SKIP=1
media='{"video":{"fps":2,"num_frames":128,"backend":"pynvvideocodec","max_width":1920,"max_height":1920,"parallel_decode":true,"decode_submission_slots":12}}'
taskset -c 36-69 .venv/bin/python vllm/multimodal/video_decoders/hevc_trail_n.py \
  --media-root /corpus/vmme2-videos --proofs /corpus/proofs.jsonl -- \
  .venv/bin/python -m vllm.entrypoints.cli.main serve "$MODEL_SNAPSHOT" \
  --served-model-name nemotron --host 127.0.0.1 --port "$PORT" \
  --tensor-parallel-size 1 --trust-remote-code --gpu-memory-utilization 0.80 \
  --max-model-len 65536 --max-num-seqs 128 --api-server-count 4 \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --allowed-local-media-path /corpus --reasoning-parser nemotron_v3 \
  --mamba-ssm-cache-dtype float32 --mm-device-do-normalize \
  --mm-processor-kwargs '{"device_resize":true}' --frontend-cuda-ipc \
  --limit-mm-per-prompt '{"image":0,"video":1,"audio":0}' --video-pruning-rate 0.5 \
  --media-io-kwargs "$media" --mm-ipc-gpu-memory-gb 16
```

For MD, use the same serving command from `serve` onward, without the launcher
or the two `PYNVVC_HEVC_*` flags. Run these clients in the server's PID and
network namespaces so they can verify warmup on all four API workers:

```bash
export PYTHONPATH="$TR/..${PYTHONPATH:+:$PYTHONPATH}"
taskset -c 70-71 python "$TR/throughput_replay.py" /corpus/manifest.json \
  c1.jsonl --port "$PORT" --concurrency 1 --requests 48
taskset -c 70-71 python "$TR/reasoning_replay.py" /corpus/reasoning-index.jsonl \
  /corpus/manifest.json c32.jsonl --port "$PORT"
```

## Archived validation

The C1 experiments used a single warm server per comparison with four
48-request blocks in ABBA order. The final caps-only A/B kept certified decode
and skipping enabled in both arms; it changed only the capability probe's
demux source. Archived measurements came from a benchmark-instrumented build
of the same route, not a rerun of the final PR commit.

| C1 comparison | Mean before | Mean after | p95 before | p95 after |
| --- | ---: | ---: | ---: | ---: |
| Certified decode: callback to sealed file | 1,096.83 ms | 926.92 ms | 1,775.35 ms | 1,455.19 ms |
| Certified caps probe: callback to sealed file | 928.75 ms | 909.42 ms | 1,460.47 ms | 1,448.96 ms |
| Initial check: unchecked to checked, both forced to stock decode | 1,399.31 ms | 1,394.89 ms | 2,137.77 ms | 2,160.67 ms |

The initial check passes the +2% mean TTFT budget (one-sided paired-video
bootstrap upper bound −0.057%). This does not measure offline certification
or launcher setup. Caps-only mean TTFT fell 2.08%; do not add that relative
effect to the file-handoff effect from a separate run. The final mean is
94.76% lower than the historical 17.348 s CPU run, not a matched CPU A/B.

| C32 reasoning | Requests/s | Output tokens/s | Mean output tokens | p95 TTFT, all requests |
| --- | ---: | ---: | ---: | ---: |
| MD | 0.49363 | 1,310.77 | 2,655.38 | 24.32 s |
| TR, before the caps-only optimization | 0.50979 | 1,420.08 | 2,785.60 | 13.86 s |

Both C32 arms completed the same 96 requests; all 96 TR requests used the
certified route. These are single runs with different answer lengths, not a
throughput confidence interval. The matching MD control in the archived
experiment was labeled `serial` for request-local fanout; it still used seven
GOP-aligned chunks with the MD scheduler.

Pixel validation compared exact sampled index, PTS, and RGB with the same MD
split schedule and reused decoders. The first 18 corpus clips passed with
nonzero skips on each; the six additional corpus clips were checked separately.
Unproven, wrong-track, changed-PPS, and temporal-layer controls skipped zero.
The included [results](results/) retain summary JSON, the 18-clip-plus-controls
receipt, and timing-only request rows. No corpus clips, annotations, model
outputs, or infrastructure logs are included.
