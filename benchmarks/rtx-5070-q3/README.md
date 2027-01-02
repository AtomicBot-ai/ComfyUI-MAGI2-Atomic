# MAGI-2 482B on a 12 GB RTX 5070

**One 5.2-second clip with stereo audio in 11m 23s.** The 214.73 GB W3A8 transformer streamed from NVMe. We ran the same Atomic Native INT8 MoE build as the 5090 benchmark.

[Watch the MP4](https://raw.githubusercontent.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/main/benchmarks/rtx-5070-q3/red-panda.mp4) · [API graph](workflow.json) · [16 steps](steps.csv) · [Measurements](metrics.json)

| Stage | Seconds |
|---|---:|
| Qwen text encoder | 29.42 |
| Sampler including initialization | 638.31 |
| Video and audio decode | 13.77 |
| Export and other graph work | 1.70 |
| **Full graph** | **683.20** |

The first step took 65.32 s. The median for steps 2–16 was 37.95 s. All 16 steps ran without a LoRA or step reuse. Seed 42, 640 × 352, 65 frames at 12.5 fps, 44.1 kHz stereo. The full machine rental with transfer charges cost $1.41 including setup.

## Telemetry by stage

The [timeline](telemetry.csv) contains 690 samples with elapsed seconds relative to the start of monitoring. The graph occupies 683 GPU samples. The [stage summary](stage-stats.csv) also includes the faster host memory monitor, with 13,634 observations during the graph. The file-cache column is part of cgroup memory. Stage peaks occur at different times and should not be added.

| Stage | GPU samples | Mean power | Peak VRAM | Peak cgroup memory |
|---|---:|---:|---:|---:|
| Text | 30 | 24.38 W | 805 MiB | 18.44 GB |
| Sampling | 638 | 108.56 W | 7,983 MiB | 27.12 GB |
| Decoders | 14 | 24.13 W | 4,992 MiB | 16.32 GB |
| Entire graph, including other work | 683 | 103.54 W | 7,983 MiB | 27.12 GB |

This log covers one full Q3 configuration. The [3060 memory profiles](../rtx-3060-mini/) use Mini and a different runtime. The [hardware guide](../../docs/HARDWARE.md) keeps those settings separate.

## How to reproduce

Follow the [node installation](../../docs/INSTALL.md). Open the [editor workflow](../../example_workflows/Q3_12GB_T2V.json) or use the [single-prompt graph](workflow.json) in the [API example](../../docs/API.md#queue-a-graph). This graph sets `vram_cache_gib=0`, `ram_cache_gib=12` and `pinned_cache_gib=12`. Pinned memory is part of the 12 GiB host cache. The GPU still holds activations, workspaces and the current weights.

- **GPU.** GeForce RTX 5070 12 GB, 250 W. Peak observed device memory was 7.80 GiB with one-second polling.
- **Software.** Linux x86-64, Python 3.12.3, NVIDIA 615.71.09, CUDA 12.8, PyTorch 2.11.0+cu128 and Transformers 5.27.1. A local [ComfyUI cf82f2a](https://github.com/Comfy-Org/ComfyUI/commit/cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733) PromptExecutor loaded only the Atomic custom node.
- **Host.** The graph peaked at 27.12 GB including file cache, sampled about every 50 ms with swap disabled. During setup, downloads and file caching drove the peak to 46.63 GB. The container had 32.07 GB of memory protection and a 91.67 GB hard limit. This run does not establish a 32 GB RAM minimum.
- **Disk.** Four direct readers reached 6.63 GB/s on 16 GiB of verified shards. The denoiser read 3.11 TB over the 16 steps. Cold setup is excluded from graph time.
- **Build.** The [19 engine checksums](engine-sha256.txt) match the [v0.1.0 Linux archive](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/tag/v0.1.0), including three binaries. The [41 transformer shard checksums](../rtx-5090-q3/weights-sha256.txt) match as well.

The [5090 comparison](../rtx-5090-q3/) used four prompts. This single-prompt run used the same first prompt and initial noise but produced [slightly different text embeddings](text_comparison.json). Its timing should be read independently. The 4.83× speedup was measured only in the four-prompt 5090 comparison.

[License](../../LICENSE) · [Notice](../../NOTICE)
