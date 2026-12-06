# Gemma 4 A4B GSQ / RCO integration

This repository contains model-specific adapters for the upstream projects:

- [IST-DASLab/GSQ](https://github.com/IST-DASLab/GSQ)
- [IST-DASLab/RCO](https://github.com/IST-DASLab/RCO)

The upstream repositories are cloned into `vendor/` by `bootstrap.sh`. They are not forked or copied into this repository.

## Local defaults

| Item | Default |
|---|---|
| Model | `/models/gemma-4-26B-A4B-it-SOMPOA-heresy` |
| llama.cpp | `/models/llama.cpp` |
| RCO database and final GGUF | `/models/gemma4-gsq-rco` |
| Large HF/GGUF intermediates | `/daten/gemma4-gsq-rco` |
| Hugging Face dataset cache | `/daten/huggingface` |
| GGUF target size | `13750MiB` |
| Runtime dtype | FP32 (GFX900 runtime baseline) |
| RCO group size | 64 |

All paths can be overridden with the environment variables used by the scripts.

## GFX900 runtime: mandatory isolated TheRock environment

The Radeon Pro WX 9100 runs this project only through the dedicated environment maintained by [phil2sat/triton-gfx900](https://github.com/phil2sat/triton-gfx900), branch `work/gfx900-flash-attention`.

Activate it with:

```bash
source ~/therock/activate axolotl
```

This selects the managed TheRock SDK, its managed CPython 3.12 base, and the Axolotl overlay at `~/therock/apps/axolotl/.venv`. The overlay reuses the base PyTorch/ROCm/Triton packages through its TheRock bridge. The pinned stack currently documents TheRock/ROCm 10.2.0, PyTorch 2.15.0, patched Triton 3.9.0, and the GFX900 FlashAttention-2 patch.

**Do not use the system Python, a system-wide ROCm installation, or `/opt/rocm` anywhere in setup, preflight, calibration, search, checkpoint building, or GGUF export.** Do not install system ROCm packages to satisfy this project. The host AMDGPU kernel driver and device permissions remain host dependencies; the user-space compiler/runtime and Python stack must come from `~/therock`.

Every pipeline entry point sources `scripts/runtime.sh`. That script:

- removes `/opt/rocm` entries from common executable, linker, compiler, and pkg-config search paths before activation;
- sources `$HOME/therock/activate axolotl`;
- requires `~/therock/apps/axolotl/.venv/bin/python` to be the selected Python;
- disables user-site packages and rejects an interpreter whose base prefix is outside `~/therock`;
- resolves the SDK with `~/therock/.venv/bin/rocm-sdk` and verifies that `ROCM_PATH` and `HIP_PATH` point to that SDK;
- imports PyTorch and verifies that it is a HIP build before allowing a pipeline stage to continue.

The runtime sets `PYTORCH_ROCM_ARCH=gfx900` and enables the GFX900 FlashAttention patch through the TheRock activation helper. The specialized Raon MLA kernel in that repository is specific to its documented MLA tensor layout; it must not be assumed to accelerate Gemma 4 attention automatically. Unsupported FlashAttention call shapes use the repository's correctness-first fallback. Gemma 4's actual attention dispatch must be measured independently.

The base TheRock repository and its active branch are part of the reproducibility record:

- Repository: [phil2sat/triton-gfx900](https://github.com/phil2sat/triton-gfx900)
- Branch: `work/gfx900-flash-attention`
- Runtime activation: `source ~/therock/activate axolotl`
- Required Python: `~/therock/apps/axolotl/.venv/bin/python`
- Required SDK resolver: `~/therock/.venv/bin/rocm-sdk`

## FP32 runtime choice and runtime estimation

FP32 is the deliberate GFX900 quantization runtime baseline in this integration. The current GSQ FP32 patch changes the model and Gumbel-logit defaults to FP32, restores floating checkpoint tensors into the configured dtype, keeps router-cache tensors in FP32, and converts RCO search deltas to FP32. It also adds optional GSQ step-level timing.

This is a throughput/runtime decision for the current WX 9100 workflow: the previous BF16 path was not the fastest practical path for the relevant quantization kernels on this GFX900 stack. The purpose of the FP32 change is to reduce end-to-end wall time and obtain an early, measured runtime estimate before committing to all 30 decoder layers. FP32 is not claimed to be universally faster for every operation; the first-layer benchmark must confirm the actual performance of this exact model, kernel dispatch, sequence length, and runtime build.

Enable the existing GSQ step instrumentation with:

```bash
GSQ_STEP_TIMING=1 GSQ_STEP_TIMING_LIMIT=3 bash scripts/run_gsq.sh
```

The timing records split optimizer work into zero-grad, quantizer forward, reference forward, quantized forward, loss, backward, and optimizer-step phases, and report peak allocated/reserved VRAM. The Gemma adapter also records per-expert calibration routing counts. These records are diagnostic measurements, not yet a complete layer ETA estimator.

Before a full run, execute a one-layer/one-expert smoke benchmark and retain:

- model revision and configuration;
- TheRock, PyTorch, HIP, Triton, and FlashAttention versions;
- exact calibration sample count and sequence length;
- per-expert routed token counts;
- warm-up and measured step times;
- per-phase timing and peak allocated/reserved VRAM;
- elapsed calibration, quantizer initialization, training, and checkpoint-write times.

Estimate full runtime from measured work rather than multiplying one arbitrary step by 30. Gemma 4 has routed experts, and expert token counts vary by layer; report dense-layer time separately from per-expert time and include calibration, initialization, validation, checkpoint I/O, RCO search, and GGUF export. A useful ETA requires at least one representative MoE layer and one dense layer. Do not start the full 30-layer run until the measured estimate is acceptable.

**Current implementation boundary:** `GSQ_STEP_TIMING=1` provides step-phase timing and memory telemetry, but the repository does not yet produce a validated automatic whole-layer or whole-run ETA. The first hardware benchmark is required to establish the actual rate on the target WX 9100.

## Hardware validation status (2026-12-06)

The following measurements were obtained on the target Radeon Pro WX 9100 using the isolated TheRock Axolotl environment:

| Component | Observed result |
|---|---|
| GPU | AMD Radeon Pro WX 9100, `gfx900` |
| PyTorch | `2.15.0+rocm10.2.0a20261022` |
| HIP | `7.17.26422` |
| Runtime activation | `source ~/therock/activate axolotl` |
| Python | `~/therock/apps/axolotl/.venv/bin/python` |

### RCO FastOBQ production-parameter microbenchmark

The production-parameter benchmark completed with `PASS`:

| Parameter | Measured/configured value |
|---|---:|
| Candidate bitwidths | 3, 4, 5, 8 |
| Group size | 64 |
| Block size | 128 |
| Per-channel | enabled |
| Symmetric quantization | enabled |
| Relative damping | 0.01 |
| Calibration rows | 2,048 |
| Gate projection | 4.5106 s |
| Up projection | 3.5183 s |
| Down projection | 0.8935 s |
| Total per expert | 8.9224 s |
| Projected 3,840-expert quantization time | 9.517 hours |
| Peak allocated GPU memory | 0.184 GiB |

The 9.517-hour figure is a linear projection for the quantization work of 3,840 experts only. It excludes model loading, calibration-data preparation, storage I/O, RCO search, checkpoint materialization, GGUF conversion, importance-matrix generation, and final size-targeted quantization. It is not an end-to-end pipeline ETA.

The benchmark emitted non-fatal warnings for optional TorchAO CUDA/CUTLASS extension libraries that are not usable in this GFX900 environment. The production FastOBQ benchmark itself returned `PASS`.

### RCO WeightStore compatibility finding

The inspected upstream WeightStore indexes files ending in `.pth`, with the filename stem parsed as the bitwidth (for example, `3.pth`, `4.pth`, `5.pth`, and `8.pth`). It can load metadata embedded in those files or from `<bitwidth>-metadata.json` / `<bitwidth>.json` sidecars.

The RCO search runner expects this per-layer candidate structure under its configured `4bit` directory. Before starting search, verify that the FastOBQ stage actually writes this exact structure and that all requested bitwidths exist for every indexed layer. The loader does not automatically treat arbitrary filenames, GGUF files, or Safetensors files as candidate weights.

### RCO expert artifact footprint and checkpoint formats

A live-host tensor-footprint calculation for the 3,840 routed experts (22,837,985,280 expert parameters) produced the following storage accounting:

| Artifact set | Bytes | GiB |
|---|---:|---:|
| Four FP32 candidate weights (3/4/5/8 bit variants) | 365,407,764,480 | 340.3125 |
| Quantized weight candidates | 91,351,941,120 | 85.078125 |
| Scale and zero-point tensors | 11,418,992,640 | 10.634765625 |
| QParams subtotal (quantized weights + scales/zero-points) | 102,770,933,760 | 95.712890625 |
| **Combined expert artifacts** | **468,178,698,240** | **436.025390625** |

These values account for expert artifacts only. They exclude the base model, dense projections, filesystem overhead, caches, temporary HF/GGUF files, and required free-space headroom. They are tensor-footprint accounting, not a measurement of filesystem free space; check the target filesystems with `df -h` before a full run.

The current `scripts/run_rco_build.sh` explicitly invokes `run_build_checkpoint.py quant` with `--format fake-quant`, `--group-size 64`, `--symmetric`, and `--no-quant-config`. This path reads the selected `<layer>/<bitwidth>.pth` candidate and writes dense BF16 weights already rounded to the selected quantization grid. It does **not** create a physically packed 3/4/5/8-bit HF checkpoint, and it does not consume the qparams sidecars.

The Python checkpoint builder also implements a `compressed-tensors` path, which requires a matching `<bitwidth>_qparams.pt` sidecar for every layer/bitwidth in the assignment and writes packed integer tensors. The current shell wrapper does not select that path. Consequently, the measured 95.71 GiB QParams subtotal is not consumed by the presently configured fake-quant build stage; it remains relevant if the packed `compressed-tensors` route is selected.

### RCO search CPU-delta transfer behavior

The current `scripts/run_rco_search.sh` passes both `--cpu-deltas` and `--weightstore-cache lazy`. With CPU deltas enabled, the inspected `WeightInterpolation.forward()` implementation calls `.to(device=W.device, dtype=W.dtype, non_blocking=True)` for each delta during each parametrization invocation. There is no persistent device-side delta cache in that implementation. This creates repeated CPU-to-device transfer requests during search and is a plausible performance bottleneck, not yet a measured one.

Do not disable CPU deltas solely from this source inspection: the option reduces persistent GPU-memory use. Measure search step time, transfer overhead, peak allocated/reserved VRAM, host RAM, and swap use before changing the setting.

### GSQ smoke-test history

A one-layer GSQ smoke run completed successfully on 2026-12-06 at approximately 13:52:

- layer 0 normal MLP projections were GPTQ-initialized;
- routed expert projections were GPTQ-initialized and trained;
- layer 0 quantized weights were loaded from the generated checkpoint;
- the run stopped at the configured `--max-layers=1` limit;
- the log ended with `Training finished.`

Earlier attempts exposed several issues in the then-current code/configuration:

- an expert received no calibration tokens;
- a timing argument was passed to a wrapper method that did not accept it;
- an expected expert checkpoint shard was missing;
- a one-step test hit a zero-division error in the temperature schedule.

Those errors did not recur in the later successful one-layer smoke run. This confirms the tested layer-0 path only; it does not prove that all 30 layers complete successfully.

### Current completion boundary

- **RCO FastOBQ:** production parameters benchmarked successfully on the target GPU; expert-only time projected at approximately 9.5 hours.
- **GSQ:** one-layer smoke test passed; full-model completion and a validated whole-run ETA remain unverified.
- **RCO search:** full search duration and end-to-end behavior remain unverified.
- **Final GGUF:** successful conversion and the requested 13,750 MiB target size remain unverified.

No full 30-layer run and no final 13–14 GB GGUF model have been completed or validated by these tests.

## Setup

Run from the repository root:

```bash
bash bootstrap.sh
bash scripts/preflight.sh
```

`bootstrap.sh` clones upstream GSQ and RCO and installs the adapters. It does not replace the existing ROCm PyTorch installation or install the CUDA-pinned upstream RCO requirements.

The preflight checks the local model configuration, the fused expert/router tensors in the safetensors index, the required Python packages, ROCm visibility, and an FP32 linear operation. All pipeline commands source `scripts/runtime.sh`, which activates the isolated TheRock Axolotl overlay and rejects system ROCm/Python paths.

## Run both upstream pipelines

To execute GSQ first and then the independent RCO-to-GGUF pipeline:

```bash
bash scripts/run_all.sh
```

This runs both algorithms as separate outputs. RCO does not consume or relabel the GSQ checkpoint as an RCO database.

## GSQ run

```bash
bash scripts/run_gsq.sh
```

The GSQ adapter keeps the upstream GPTQ initialization and Gumbel-Softmax trainer. It handles Gemma 4 A4B's nested checkpoint names, fused expert tensors, routed expert calibration, and layer-local expert streaming.

The current GSQ adapter deliberately rejects non-zero `hidden_size_per_layer_input` (PLE). The RCO adapter has PLE-aware replay. The GSQ run uses the official GSQ dataset loader and `data.dataset_name: c4`; no custom text-file calibration format is used.

Optional layer-limited smoke run:

```bash
GSQ_MAX_LAYERS=1 bash scripts/run_gsq.sh
```

## RCO to GGUF run

Run the complete RCO pipeline:

```bash
bash scripts/run_rco_pipeline.sh
```

The stages are:

1. Upstream RCO FastOBQ calibration and quantization for each routed expert, with 3/4/5/8-bit candidates. Dense MLP and attention weights stay FP32 in the HF intermediate; the GGUF export maps them to Q8_0.
2. Upstream RCO projected-Gumbel bitwidth search, grouped per expert.
3. RCO fake-quant HF checkpoint materialization.
4. GGUF conversion, importance-matrix generation from the official RCO C4 loader, and size-targeted llama.cpp quantization.

The RCO database is written to:

```text
/models/gemma4-gsq-rco/rco/gemma-4-26B-A4B-it-SOMPOA-heresy/4bit
```

The large HF checkpoint and BF16 GGUF are staged on `/daten` to keep the NVMe volume from filling. After a successful export, the BF16 GGUF conversion intermediate is removed by default; set `CLEAN_INTERMEDIATES=0` to keep it. The generated HF checkpoint is retained. The final GGUF is written to `/models/gemma4-gsq-rco`.

The RCO search defaults to a 4.5-bit average budget over expert weights. The GGUF stage defaults to 13,750 MiB. The tensor-type file pins attention and dense MLP matrices to Q8_0 and router/norm tensors to F32; expert matrices are left to llama.cpp's importance-matrix-guided target-size allocator. Set `GGUF_TENSOR_TYPE_FILE` to use a different llama.cpp tensor override file.

llama.cpp must already be built with `llama-imatrix` and `llama-quantize` available under `/models/llama.cpp/build/bin`.

## Individual RCO stages

```bash
bash scripts/run_rco_quantize.sh
bash scripts/run_rco_search.sh
bash scripts/run_rco_build.sh
bash scripts/run_gguf_export.sh
```

Set `FORCE=1` on the full pipeline to delete and rebuild the existing RCO database, HF output checkpoint, and generated GGUF files. Use it only when a complete rebuild is intended. Set `LLAMA_CPP_ROOT` only if llama.cpp is not at `/models/llama.cpp`.

## Important implementation boundary

GSQ and RCO are separate upstream algorithms with different checkpoint and calibration formats. This repository provides separate executable pipelines; it does not pretend that an RCO FastOBQ database is a GSQ checkpoint or silently convert one algorithm's quantization parameters into the other's.

The integration code is source-checked against the upstream APIs and includes local preflight checks. A complete 30-layer run on the Radeon Pro WX 9100, a successful GGUF conversion, and the final 13,750 MiB file size have not yet been executed or verified in this environment.
