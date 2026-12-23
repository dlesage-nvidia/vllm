# Nemotron frontend video CUDA IPC replay

This opt-in single-GPU video path decodes and resizes frames on the GPU in
the API worker. The engine imports a one-use CUDA IPC reference rather than
receiving the decoded frames through host memory. The producer retains the
GPU allocation until the reader acknowledges completion on its CUDA stream.

On top of the PyNvVideoCodec 3.0.0 HEVC-guard replay configuration, add
`--frontend-cuda-ipc`, `--shutdown-timeout 55`, and
`--limit-mm-per-prompt '{"video":1,"image":0,"audio":0}'`. Remove
`--trust-request-mm-kwargs`. Keep `device_resize` enabled, prefix and processor
caches disabled, four API workers, CUDA MPS, and a 16 GiB total GPU IPC memory
budget.
This benchmark path is not a general mixed-media or multi-GPU configuration.

The pinned Super VL NVFP4 Video-MME-v2 replay uses the Step 5 request order:
24 sequential one-token requests at C1 and 96 exact-token reasoning-trace
requests at C32. See the replay kit for the pinned files, runtime and commands.
C32 p95 and p99 exclude the first 32 starts. Trace replay verifies exact token
sequences; it is not a free-running accuracy or throughput comparison.

To verify resized RGB, sampled indices and PTS across a producer and a separate
consumer, run `verify_pixels.py` on a CUDA device in the replay image with
`VLLM_PYNVVC_HEVC_TRAIL_N=1`. Mount the pinned media at `/corpus`, the replay's
`manifest.json` at `/kit/manifest.json`, and Super VL's image processor config
at `/processor.json`. Use the patched PyNvVideoCodec 3.0.0 build described in
`../hevc_trail_n/README.md`.
