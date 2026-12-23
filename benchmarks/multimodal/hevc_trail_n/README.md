# Request-time HEVC skip replay

Step 5 extends Step 4's existing parallel decode planner. The same packet
scan that finds split points also checks the current request's staged video.
It does not require a startup input list, cache eligibility across requests,
or make a second pass over compressed packets.

The guard requires an unfragmented HEVC MP4 with one sample description,
a fixed single-layer parameter-set chain, and complete, unambiguous packet
timestamps. The decode callback skips only qualifying base-layer `TRAIL_N`
pictures with a valid PTS strictly before the exact seek cutoff. A failed
proof retains Step 4 behavior. The decoder pool size, oldest-ready-video
ordering, frame sampling, and byte budgets are unchanged.

## Codec build

Use the PyNvVideoCodec 3.0.0 source release, Python 3.14, CUDA 13.1, CMake,
Ninja, dlpack 0.8, pybind11 2.13.6, and NVTX 3.1.0. Set `PATCH_DIR` to this
directory and run from the extracted `PyNvVideoCodec_3.0.0` directory:

```sh
git apply --check "$PATCH_DIR/pynvvideocodec-3.0.0.patch"
git apply "$PATCH_DIR/pynvvideocodec-3.0.0.patch"
g++ -std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined \
  -fno-sanitize-recover=all -I.. "$PATCH_DIR/test_guard.cpp" -o /tmp/test_guard
ASAN_OPTIONS=detect_leaks=0 /tmp/test_guard

export USE_NVTX=1 DLPACK_SOURCE_DIR=/path/to/dlpack-0.8
export SETUPTOOLS_EXT_SUFFIX=$(python3.14 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=103 -DPython_EXECUTABLE=$(command -v python3.14) \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DFETCHCONTENT_SOURCE_DIR_PYBIND11=/path/to/pybind11-2.13.6 \
  -DFETCHCONTENT_SOURCE_DIR_NVTX_CPP=/path/to/NVTX-3.1.0
cmake --build build --target PyNvVideoCodec_131 PyVersionCheck --parallel 16
```

For the replay, install the aarch64 PyNvVideoCodec 3.0.0 wheel and prepend a
directory containing the patched `PyNvVideoCodec` package to `PYTHONPATH`.
Populate it with `src/PyNvVideoCodec` Python modules and subpackages, the
two built extension modules, and the bundled `external/ffmpeg/lib/aarch64`
FFmpeg shared libraries. Also prepend the package directory to
`LD_LIBRARY_PATH`. Check `PyNvVideoCodec.__file__` points at that package
before starting the server.

## Measurements

- Start from Step 4 (`e2ceb4d1d2fad975a8f9cfbd8c5ae540a8324184`) and its
  settings: one GB300, 34 server cores in `performance` mode, four API
  workers, CUDA MPS, 16 GiB total multimodal IPC, no prefix or multimodal
  processor cache, parallel decode across the detected NVDECs, GPU resize.
- Use vLLM image
  `vllm/vllm-openai@sha256:206f242402932fa9b6d1a9f8887a52f0ff591c9764ed6f06177ff211d8b5f02a`
  and overlay the changed modules. Use NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4,
  revision `ae1368329b1fc76b71534c5d04b87b35d9cc6e15`, and the exact-token
  replay kit's Video-MME-v2 manifest (revision
  `6e4bebb03202e1ddbf3d37703e560e51c5aa2d64`). Do not transcode the clips.
- `VLLM_PYNVVC_HEVC_TRAIL_N=check` runs the proof but disables skipping;
  `1` allows skipping; unset leaves it disabled. Run the 24 warm C1
  one-output-token requests in each mode of interest. Require identical
  request bodies, prompt token counts, and first token IDs.
- Run the `1` arm at concurrency 32 with the same 96 canonical prompts
  and 248,551 output token IDs. Verify all prompt hashes and output IDs.
  Report p95 TTFT after the first 32 starts and throughput over all 96.
  The canonical trace SHA-256 is
  `d3a4c44f66ae2cd0c4530a48580f90304e7dc85c79355bce5ab2de7573bc5b56`;
  the portable kit preserves the prompts and IDs while rebinding the index.

Untimed qualification requires exact sampled RGB, original frame indices
and native PTS with reused decoders and split boundaries. Require actual
skips on positive clips and zero on fragmented MP4, temporal-layer,
parameter-set-change, and forced-fallback controls.

The replay candidate matched RGB, sample index and native PTS in 28 paired
cases (3,584 samples per arm), with 125,764 skips and zero skips on the
negative controls. Twenty-three of 24 benchmark clips qualified. The
check-only C1 arm took 1.531 s mean versus 1.518 s for Step 4 (+0.84%).
With skipping enabled, C1 mean was 1.208 s and p95 was 1.671 s. C32 p95
after the first 32 starts was 3.216 s (Step 4: 9.403 s); exact-token replay
throughput was 0.493 req/s (Step 4: 0.479 req/s).

Keep this replay candidate opt-in. For production, the MP4 metadata walk
must explicitly preserve stock behavior when the first `moov` is too large
or unreadable and another `moov` follows; that fallback case is not covered
by this benchmark qualification.
