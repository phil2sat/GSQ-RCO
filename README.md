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
| Runtime dtype | BF16 |
| RCO group size | 64 |

All paths can be overridden with the environment variables used by the scripts.

## Setup

Run from the repository root:

```bash
bash bootstrap.sh
bash scripts/preflight.sh
```

`bootstrap.sh` clones upstream GSQ and RCO and installs the adapters. It does not replace the existing ROCm PyTorch installation or install the CUDA-pinned upstream RCO requirements.

The preflight checks the local model configuration, the fused expert/router tensors in the safetensors index, the required Python packages, ROCm visibility, and a BF16 linear operation.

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

1. Upstream RCO FastOBQ calibration and quantization for each routed expert, with 3/4/5/8-bit candidates. Dense MLP and attention weights stay BF16 for the Q8_0 GGUF stage.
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
