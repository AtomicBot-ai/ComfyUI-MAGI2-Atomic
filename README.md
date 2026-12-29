<img src="docs/logo.png" width="72" alt="Atomic Chat">

# Atomic MAGI-2 for ComfyUI

Generate video with stereo audio in ComfyUI. Atomic streams quantized weights from RAM and NVMe to an NVIDIA GPU. Our CUDA sampler groups tokens from four clips by expert so it can process them together on INT8 Tensor Cores. Attention stays separate for each clip.

[**Watch the four pairs**](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/Atomic-MAGI-2-Q3-comparison.mp4) · [Checkpoint access](#weights) · [Install](#install) · [12 GB setup](benchmarks/rtx-5070-q3/) · [RTX 5090 benchmarks](benchmarks/) · [Interactive viewer ZIP](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/Atomic-MAGI-2-viewer.zip)

[![The same dragon prompt on MAGI-2-ComfyUI and Atomic. Q3 sampler times for four videos on one RTX 5090.](docs/benchmark.jpg)](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/Atomic-MAGI-2-Q3-comparison.mp4)

**[One video on a 12 GB RTX 5070](benchmarks/rtx-5070-q3/)** in 11m 23s, with 7.80 GiB peak GPU memory. The graph used up to 27.12 GB of host RAM. Setup reached 46.63 GB including file cache. The host allowed more than 32 GB. [Single-clip workflow](benchmarks/rtx-5070-q3/workflow.json) · [Watch the result](https://raw.githubusercontent.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/main/benchmarks/rtx-5070-q3/red-panda.mp4).

**Four videos on one RTX 5090 in 6m 44s** from prompts to MP4, with all 16 steps and no LoRA. Each clip lasts 5.2 seconds at 640 × 352, 12.5 fps with 44.1 kHz stereo. We used one 32 GB RTX 5090, 178.8 GiB of available system RAM and a fast NVMe drive.

| Four prompts · same W3A8 checkpoint | [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/1c3e9d2c3246bc332a4f85fb1e9d73ad475780c8) | Atomic |
|---|---:|---:|
| Sampler, including initialization | 31m 12s | **6m 27s** |
| Peak observed GPU memory | 18.93 GiB | 26.72 GiB |
| Prompts to MP4 | 31m 26s (stage sum) | **6m 44s** (wall clock) |

The **4.83×** speedup applies to sampling in this single paired run. Upstream used its existing 3-bit fallback. Its total sums separate measurements of encoding, sampling, decoding and export. We timed the full Atomic graph continuously. [Inspect the method, timings and trade-offs](benchmarks/rtx-5090-q3/).

> **Non-commercial use only under the [MAGI Model Community License](LICENSE).** Use by a for-profit entity including internal evaluation requires prior written authorization from Sand AI. Sections III–V and Annex 1 apply, including restrictions on redistribution, training other models and acceptable use. [Notice](NOTICE) · [Modifications](CHANGES.md)

## Install

The same Linux x86-64 build ran on the RTX 5070 (12 GB) and RTX 5090 (32 GB), both SM 120, with Python 3.12 and PyTorch 2.11.0+cu128. The archive filename refers to the first test machine. For another GPU, build for its CUDA architecture and verify kernel compatibility. Use the [prebuilt archive](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases) with the matching environment or build from source. For the archive, verify `SHA256SUMS`, extract the node under `custom_nodes/` and install its `requirements.txt` in the ComfyUI environment.

For a source build, start in the **ComfyUI root** with its virtual environment active and CUDA Toolkit 12.8 installed. The build needs nvcc, cuBLAS, CMake 3.24+, a C++20 compiler and development headers for OpenSSL and nlohmann-json.

```bash
git clone https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic.git custom_nodes/ComfyUI-MAGI2-Atomic
NODE=custom_nodes/ComfyUI-MAGI2-Atomic
python -m pip install -r "$NODE/requirements.txt"
sudo apt-get install build-essential cmake libssl-dev nlohmann-json3-dev
PYTHON="$(command -v python)" CUDA_HOME=/usr/local/cuda-12.8 ATOMIC_ARCH=120 bash "$NODE/build.sh"
python -B "$NODE/tests/check_nodes.py"
```

## Weights

Download **[Q2 E8P](https://huggingface.co/AtomicChat/MAGI-2-E8P-2bit#how-to-run)**, **[Q3 W3A8](https://huggingface.co/AtomicChat/MAGI-2-W3A8#how-to-run)** or **[Q4 W4A8](https://huggingface.co/AtomicChat/MAGI-2-W4A8#how-to-run)** from Hugging Face without signing in. The GitHub release includes the engine and workflows.

| Weight format | Transformer on disk | Engine path | Measured runs |
|---|---:|---|---|
| [Q3 · W3A8](https://huggingface.co/AtomicChat/MAGI-2-W3A8) | 214.73 GB | Native INT8 MoE | [1 MP4 in 2m 49s](benchmarks/rtx-5090-single/) · [4 in 6m 44s](benchmarks/rtx-5090-q3/) |
| [Q4 · W4A8](https://huggingface.co/AtomicChat/MAGI-2-W4A8) | 274.98 GB | Native INT8 MoE or Triton | [1 MP4 in 3m 58s](benchmarks/rtx-5090-single/) |
| [Q2 · QuIP# E8P](https://huggingface.co/AtomicChat/MAGI-2-E8P-2bit) | 137.27 GB | Native MMA or patched Triton | [1 MP4 in 2m 43s](benchmarks/rtx-5090-single/) |

The older runs used different systems and software. Only the headline Q3 comparison holds the checkpoint and machine fixed across the two engines. [Earlier measurements](benchmarks/previous-runs/) · [Q4 graph](examples/Q4_16step_INT8_MoE.json) · [Q2 E8P graph](examples/Q2_16step_E8P_fused.json). E8P and QTIP have different layouts. The native Q2 path reads E8P.

**One prompt on the same RTX 5090.** Q2 **2m 43s** · Q3 **2m 49s** · Q4 **3m 58s**. All three runs used the same text embeddings and initial noise. Q2 uses E8P with BF16 MMA. Q3 and Q4 use INT8 MoE. These are single runs. [Video comparison](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-Q2-Q3-Q4.mp4) · [Interactive ZIP](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-Q2-Q3-Q4-viewer.zip) · [Protocol and metrics](benchmarks/rtx-5090-single/).

**[Quality across all 195 frames](benchmarks/rtx-5090-quality/)** · At native size, mean MUSIQ was **56.41 for Q2, 63.36 for Q3 and 63.60 for Q4**. At a 512 px long edge, the Q3–Q4 gap grew from 0.24 to 2.07 points. One prompt cannot establish equal quality. [Download the interactive charts with all three videos](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/MAGI-2-RTX-5090-quality.html).

Use the download and checksum instructions for your checkpoint. Keep the 672-byte `audio_latent_stats.safetensors` file directly under `models/diffusion_models/`. Reserve additional space for the companion models, temporary files and outputs.

- [Q2](https://huggingface.co/AtomicChat/MAGI-2-E8P-2bit#how-to-run) uses a single `models/diffusion_models/magi2_e8p_2bit.safetensors` file and the [E8P graph](benchmarks/rtx-5090-single/q2/workflow.json). The native path includes E8P decoding.
- [Q3](https://huggingface.co/AtomicChat/MAGI-2-W3A8#how-to-run) and [Q4](https://huggingface.co/AtomicChat/MAGI-2-W4A8#how-to-run) each have 41 shards. Keep the index, config and shards together under `models/diffusion_models/magi2_w3a8/` or `models/diffusion_models/magi2_w4a8/`. Use the [Q3 graph](benchmarks/rtx-5090-single/q3/workflow.json) or [Q4 graph](benchmarks/rtx-5090-single/q4/workflow.json).

## Companion models

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) from the ComfyUI root. The measured graph uses [Alissonerdx’s text encoder](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI), the [Qwen tokenizer](https://huggingface.co/Qwen/Qwen3.5-27B), [TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) and [EAR VAE](https://huggingface.co/earlab/EAR_VAE).

```bash
hf download Alissonerdx/MAGI-2-ComfyUI qwen3.5_27b_w4a8_int.safetensors \
  --local-dir models/text_encoders
hf download Qwen/Qwen3.5-27B --include '*.json' \
  --local-dir models/text_encoders/Qwen3.5-27B
hf download sand-ai/MAGI-2-TurboVAED config.json model.safetensors \
  --local-dir models/vae/turbo_vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt \
  --local-dir models/vae/ear_vae
```

## Run the batch

Restart ComfyUI. For a 12 GB RTX 5070 use the [one-clip preset](benchmarks/rtx-5070-q3/workflow.json). The nodes appear under `Atomic/MAGI-2`. The [four-prompt example](examples/Q3_16step_INT8_MoE.json) is an API graph. Queue it on the local server from the ComfyUI root.

```bash
GRAPH=custom_nodes/ComfyUI-MAGI2-Atomic/examples/Q3_16step_INT8_MoE.json
python - "$GRAPH" <<'PY'
import json, sys, urllib.request
from pathlib import Path
graph = json.loads(Path(sys.argv[1]).read_text())
payload = json.dumps({"prompt": graph}).encode()
request = urllib.request.Request("http://127.0.0.1:8188/prompt", payload,
                                 {"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=30) as reply:
    print(reply.read().decode())
PY
```

For the 5070 use `GRAPH=custom_nodes/ComfyUI-MAGI2-Atomic/benchmarks/rtx-5070-q3/workflow.json` in the first line. The one-clip graph writes to the main output folder.

The server returns a prompt ID. Find the videos in `output/video/Atomic/` when the job finishes. In node `1`, separate new prompts with a line containing only `---`. The example uses seeds 42–45, one per prompt. For fewer than 178.8 GiB of available RAM, lower `ram_cache_gib` and start with `pinned_cache_gib=0`. The pinned cache is part of the RAM cache. Lower cache limits increase disk traffic.

## Inside the sampler

- [Token grouping](native/batched.cuh) combines work for the same expert across prompts.
- [Expert kernels](native/experts.cu) unpack W3A8 to INT8. [Tensor Core operations](native/mma.cuh) use per-row activation scales.
- [Weight transfers](native/transfers.hpp) overlap reads from NVMe and host memory with computation.
- [The denoiser](native/denoise.cpp) runs as a native process. The ComfyUI nodes handle text encoding, orchestration, decoding and export.

Use the [two-step probe](examples/Q3_probe_INT8_MoE.json) for kernel work. Keep the schedule at 16 steps. This probe stops early and produces timing data. The measured speedup covers the full Q3 batch only. Other formats in [examples](examples/) are experimental.

## Credits

[Sand AI](https://github.com/SandAI-org/MAGI-2) created MAGI-2. This independent fork is based on [alisson-anjos/MAGI-2-ComfyUI at 7ffebb5](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/7ffebb578eb8de1669a228dcb903f0e00fa1f81a). The benchmark used a later [unmodified upstream commit](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/1c3e9d2c3246bc332a4f85fb1e9d73ad475780c8). [Atomic Chat](https://github.com/AtomicBot-ai/Atomic-Chat) built the Q3 checkpoint and native sampling path.

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
