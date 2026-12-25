# Step 7: Copy and scan in parallel

This opt-in change builds on the frontend CUDA IPC path. On an allowed local
regular file supplied at request time, the frontend copies compressed bytes
into a request-owned snapshot. While the background copy runs, the scanner
can fill any extent it needs. Each extent is copied once. Only a completed,
sealed snapshot is handed to the workers. On qualifying HEVC media there is
one full packet scan per request; each worker checks its own index, including
after reopening. If the index cannot be proven, use stock decoding. There
is no startup file list, persistent index or cross-request cache.

This implementation requires Linux memfd sealing, sendfile and `/proc/self/fd`.
The compressed local file limit is 4 GiB. A failed host capture is not a
guaranteed stock fallback. HTTP and inline media retain the previous path.

## Build and run

Use the pinned PyNvVideoCodec 3.0.0 release and toolchain in
`../hevc_trail_n/README.md`. Apply its `pynvvideocodec-3.0.0.patch` first,
then **before compiling** apply this directory’s `worker-index.patch` to the
same source tree (`git apply --check`, then `git apply`). Build the decoder
and install both its extension and its patched Python modules as described
there. Retain the configured Ninja directory and bundled FFmpeg libraries.
The stock wheel alone does not implement this path.

With the Python interpreter used to build the decoder, run:

```sh
python build_capture.py /path/to/codec/source /path/to/codec/build /new/capture-directory
export PYTHONPATH=/new/capture-directory:$PYTHONPATH
python -c 'import _capture_plan, PyNvVideoCodec as n; assert hasattr(n.SimpleDecoder, "_get_verified_index_batch")'
g++ -std=c++17 -pthread -Wall -Wextra -Werror test_spool.cpp -o /tmp/test_spool && /tmp/test_spool
```

The helper patches a **private copy** of the demuxer header for the scanner.
Do not install that copy into the worker decoder. Both use the same FFmpeg ABI.
Starting with the Step 6 settings in `../frontend_video_ipc/README.md`, set
`VLLM_PYNVVC_LOCAL_FILE_SNAPSHOT=1` and `VLLM_PYNVVC_HEVC_TRAIL_N=1` on all
API workers. Use the replay kit's exact request order, prompts and warm-up.

On the measured overlay, the mean/p95 HTTP C1 TTFT was 776.40/1050.03 ms
(24 questions in forward and reverse order). The C32 reasoning-trace replay
completed 96 requests and 248,551 output tokens in 188.013 s: 0.510602 req/s,
1321.99 output tok/s, and 2.401/3.040 s post-wave p95/p99 TTFT. The Step 6
comparison uses separate server starts, not an interleaved patch A/B.
