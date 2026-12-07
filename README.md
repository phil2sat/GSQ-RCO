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
| RCO database, search workspace, and final GGUF | `/server/models/gemma4-gsq-rco` |
| Large HF/GGUF intermediates and search offload | `/daten/gemma4-gsq-rco` |
| Hugging Face dataset cache | `/daten/huggingface` |
| GGUF target size | `13750MiB` |
| Runtime dtype | FP32 (GFX900 runtime baseline) |
| RCO FastOBQ input-column group size | 64 |
| RCO calibration microbatch size | 8 sequences |
| RCO expert activation cache limit | 8 GiB host RAM |
| Minimum host memory available during capture | 6 GiB |

All paths can be overridden with the environment variables used by the scripts.

## Current run logging

Every project shell entry point sources `scripts/runtime.sh`, which starts the shared live log at:

```text
/tmp/current_run.log
```

The first entry point truncates the previous log. Nested stages and child processes append to the same file; stdout and stderr are also forwarded to the invoking terminal. Each shell stage prints its script path, PID, parent PID, and the log path. RCO timing records include wall time, process CPU time, resident/high-water/swap memory, available host memory, and GPU allocated/reserved/peak memory.

Monitor the active process:

```bash
tail -f /tmp/current_run.log
```

Filter RCO measurements:

```bash
grep '\\[RCO TIMING\\]' /tmp/current_run.log
```

Use Ctrl+C in the terminal running the pipeline to stop the active stage. The stage PID is printed in the log for process inspection and targeted termination. A standalone diagnostic or audit command must source `scripts/runtime.sh` before invoking Python so it uses the same log.

## RCO distributed networking

The RCO quantization runner launches one worker on this host. Its distributed rendezvous and backend sockets are restricted to IPv4 loopback; this is a process-level setting and does not change the host's network configuration.

- Static rendezvous uses `MASTER_ADDR=127.0.0.1` and `MASTER_PORT=${RCO_MASTER_PORT:-29500}`.
- Gloo is bound to the loopback interface with `GLOO_SOCKET_IFNAME=lo`.
- RCCL is bound to the exact loopback interface with `NCCL_SOCKET_IFNAME==lo` and forced to IPv4 with `NCCL_SOCKET_FAMILY=AF_INET`.
- The launcher uses `--rdzv-backend=static`; it intentionally does not use `--standalone`, which would select an automatically allocated `localhost:0` rendezvous endpoint for a single-node job.
- Set `RCO_MASTER_PORT` to another free TCP port when the default `29500` is already occupied. Valid values are 1–65535.

The runner prints the selected address, port, and interfaces before preflight. No external hostname, LAN interface, or IPv6 socket is required for this single-process job.

## Remote storage and data placement

`/server/models` is the designated persistent model/artifact share on `phil2sat-lan`. The operator reports a 1 Gbit/s network link and approximately `988G` of available capacity. These are operator-reported values, not yet independently verified measurements: the actual free space, filesystem type, mount persistence, write permissions, and sustained read/write throughput must be checked on the host before the full database is generated.

| Data | Default location |
|---|---|
| Base Gemma 4 model (source; do not move implicitly) | `/models/gemma-4-26B-A4B-it-SOMPOA-heresy` |
| RCO FastOBQ candidates and qparams | `/server/models/gemma4-gsq-rco/rco/<model>/4bit` |
| RCO search workspace | `/server/models/gemma4-gsq-rco/rco-search` |
| RCO search assignment JSON | Alongside the candidate database in its `4bit` directory |
| RCO HF fake-quant checkpoint | `/daten/gemma4-gsq-rco/rco-hf` |
| RCO search disk-offload files | `/daten/gemma4-gsq-rco/rco-search-offload` |
| GGUF conversion work, BF16 intermediate, prompts, and imatrix | `/daten/gemma4-gsq-rco/gguf-work` |
| Precomputed model-matched llama.cpp importance matrix | `/models/gemma-4-26B-A4B-it-SOMPOA-heresy/gemma-4-26B-A4B-it-SOMPOA-heresy.imatrix.gguf` |
| Final size-targeted GGUF | `/server/models/gemma4-gsq-rco/gemma4-a4b-13750MiB.gguf` |
| llama.cpp checkout | `/models/llama.cpp` |
| Hugging Face dataset/model cache | `/daten/huggingface` |

The RCO shell runners now default their persistent candidate database, search workspace, and final GGUF to `/server/models`. The large fake-quant HF checkpoint, GGUF conversion intermediate, importance matrix, Hugging Face caches, and RCO search disk-offload directory remain on `/daten` to avoid unnecessary network-backed scratch I/O. The original model and llama.cpp checkout remain at their existing `/models` paths.

A precomputed importance matrix is already available at `/models/gemma-4-26B-A4B-it-SOMPOA-heresy/gemma-4-26B-A4B-it-SOMPOA-heresy.imatrix.gguf`. It comes from the [mradermacher i1-GGUF repository](https://huggingface.co/mradermacher/gemma-4-26B-A4B-it-SOMPOA-heresy-i1-GGUF), whose model card lists a dedicated 0.2 GB `imatrix` GGUF artifact for creating custom quants and identifies the matching SOMPOA-heresy fine-tune in its model lineage. The operator has confirmed that this is the intended model-specific matrix. `scripts/run_gguf_export.sh` automatically selects this file when it exists and `IMATRIX_FILE` has not been explicitly set. When selected, the runner skips both C4 prompt export and `llama-imatrix` generation; set `IMATRIX_FILE` to another existing matrix to override it. If the default file is absent, the runner falls back to generating a fresh matrix from C4.

The measured expert-artifact footprint is approximately 436.03 GiB (468.18 GB decimal), excluding the base model and temporary/intermediate files. At a sustained 100 MB/s, a single bulk transfer of that amount would take roughly 78 minutes. This is only a bandwidth calculation, not a NAS benchmark. Many small files, metadata operations, random reads, mount behavior, and concurrent workloads can reduce effective throughput. The 1 Gbit/s link is expected to be adequate for the long FastOBQ workload, but the actual mount and throughput must be validated before relying on it.

Run these read-only checks through the SSH bridge before a long write:

```bash
cd /home/phil2sat/GSQ-RCO
findmnt -T /server/models
df -hT /server/models
df -i /server/models
test -d /server/models && test -w /server/models
```

Do not infer available capacity from the reported `988G` figure alone. Confirm it with `df -hT`, and confirm that `/server/models` is mounted from the expected remote filesystem rather than being an ordinary local directory. A controlled write/read throughput test should be completed before the first full candidate-database run.

## SSH bridge and remote-host handoff

The compute host is `phil2sat-lan`; the repository checkout observed on that host is `/home/phil2sat/GSQ-RCO`. Remote shell work is relayed through the operator-provided SSH bridge. The bridge transport and credentials are external to this repository: do not add private keys, passwords, tokens, or other credentials to Git.

### Request format (strict)

Every remote command must be requested using a new assistant message in this exact structure. Explain the command in one or more sentences first, add a blank line, write `SSH_BRIDGE_COMMAND` alone on its own line, then place exactly one JSON object in a `json` fenced code block immediately below it. End the message after the closing code fence.

```text
I will inspect the remote mount and available capacity. This command is read-only.

SSH_BRIDGE_COMMAND
```