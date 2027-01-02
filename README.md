<img src="docs/logo.png" width="64" alt="Atomic Chat">
<a name="atomic-magi-2-for-comfyui"></a>

# MAGI-2 for ComfyUI

Generate video and stereo sound from **text or a starting image** on one NVIDIA GPU. Atomic Chat's independent node for [MAGI-2](https://github.com/SandAI-org/MAGI-2) runs the sampler in C++ and CUDA, streaming quantized experts from GPU memory, RAM and NVMe.

[**Mini weights · 39.63 GB**](https://huggingface.co/AtomicChat/MAGI-2-W3A8-38E) · [**Download v0.2.0**](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/tag/v0.2.0) · [Install](docs/INSTALL.md) · [11 editor workflows](examples/README.md) · [Benchmarks](benchmarks/) · [Compare 16 videos offline](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-v0.2.0-Gallery.zip)

[![Mini renders of a skater at the beach, a red panda in the rain and a wave at sunset](docs/mini-preview.gif)](benchmarks/mini/)

[**Watch the Mini reel**](https://huggingface.co/AtomicChat/MAGI-2-W3A8-38E/resolve/main/assets/magi-2-mini.mp4) · [Skater · image to video](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-I2V-10.mp4) · [Red panda · text to video](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-Panda-8.mp4) · [Sunset surf · standalone RTX 3060](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-3060-Surf-8.mp4)

## Start here

| I want to… | Open |
|---|---|
| Run with public weights | [Full Q3 on a 12 GB RTX 5070](example_workflows/Q3_12GB_T2V.json) · [Get the files](docs/INSTALL.md#weights) |
| Use the smaller 39.63 GB checkpoint | [Get Mini](https://huggingface.co/AtomicChat/MAGI-2-W3A8-38E) · [Setup](docs/MINI.md) · [Eight-step workflow](example_workflows/Mini_Panda_T2V.json) |
| Animate a photo | [Image-to-video guide](docs/I2V.md) · [Opening image](examples/inputs/rock-on.png) · [16-step result](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-I2V-16.mp4) |
| Choose cache settings | [GPU, RAM and disk guide](docs/HARDWARE.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) |
| Queue a job from code | [API and node reference](docs/API.md) · [Probe two steps](docs/MINI.md#check-the-setup) |

## Measurements

Each clip is 5.2 seconds with stereo audio. **Time to MP4** excludes downloads, installation and server startup. Different rows use different checkpoints, hardware and settings.

| GPU and runtime | Checkpoint | Request | Time to MP4 |
|---|---|---|---:|
| [RTX 5090 · ComfyUI](benchmarks/rtx-5090-mini/) | Mini | Text · 640 × 352 · 8 steps | **1m 27s** |
| [RTX 5090 · ComfyUI](benchmarks/rtx-5090-mini/#image-to-video) | Mini | Image · 512 × 912 · 16 steps | **4m 28s** |
| [RTX 3060 12 GB · standalone](benchmarks/rtx-3060-mini/) | Mini | Text · 640 × 352 · 8 steps · mean of 3 | **5m 42s** |
| [RTX 5070 12 GB · ComfyUI](benchmarks/rtx-5070-q3/) | Full Q3 | Text · 640 × 352 · 16 steps | **11m 23s** |
| [RTX 5090 · ComfyUI](benchmarks/rtx-5090-q3/) | Full Q3 | 4 prompts · 640 × 352 · 16 steps | **6m 44s total** |

**4.83× faster sampling** in one [four-prompt comparison](benchmarks/rtx-5090-q3/) against the upstream Q3 fallback on the same RTX 5090. This ratio covers the full Q3 sampler only. [Watch the pairs](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.1.0/Atomic-MAGI-2-Q3-comparison.mp4) · [Q2 vs Q3 vs Q4](benchmarks/rtx-5090-single/) · [Quality metrics](benchmarks/rtx-5090-quality/)

## Install

1. [Install the Linux SM120 package](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/ComfyUI-MAGI2-Atomic-v0.2.0-Linux-x86_64-SM120-cu128.zip) or [build for your NVIDIA GPU](docs/INSTALL.md#build-from-source). Replace both native binaries when upgrading from v0.1.0.
2. Install one checkpoint and the [companion models](docs/INSTALL.md#companion-models). The package contains no weights.
3. Restart ComfyUI, drag an [editor JSON](example_workflows/) onto the canvas and choose **Run**. For I2V, load one image first.

## Weights

[**Mini W3A8-38E · 39.63 GB**](https://huggingface.co/AtomicChat/MAGI-2-W3A8-38E) · [Q2 E8P · 137.27 GB](https://huggingface.co/AtomicChat/MAGI-2-E8P-2bit) · [Q3 W3A8 · 214.73 GB](https://huggingface.co/AtomicChat/MAGI-2-W3A8) · [Q4 W4A8 · 274.98 GB](https://huggingface.co/AtomicChat/MAGI-2-W4A8)

All four checkpoints are public. Sizes cover the transformer. [Compare models on Hugging Face](https://huggingface.co/collections/AtomicChat/magi-2-482b-by-atomic-chat) · [Disk requirements](docs/HARDWARE.md)

<a name="companion-models"></a>
<a name="run-the-batch"></a>
<a name="inside-the-sampler"></a>

[Companion models](docs/INSTALL.md#companion-models) · [Run the batch](docs/API.md#queue-a-graph) · [Inside the sampler](docs/API.md#inside-the-sampler) · [Contributing](CONTRIBUTING.md) · [Report an issue](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/issues)

## Credits and terms

[Sand AI](https://github.com/SandAI-org/MAGI-2) created MAGI-2. This independent modification builds on [alisson-anjos/MAGI-2-ComfyUI at 7ffebb5](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/7ffebb578eb8de1669a228dcb903f0e00fa1f81a). [Atomic Chat](https://github.com/AtomicBot-ai/Atomic-Chat) built the native sampler and Mini checkpoint. Thanks to [@tobitege](https://github.com/tobitege) for improving Triton and HIP portability in [#2](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/pull/2) and [#3](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/pull/3).

**Non-commercial use under the [MAGI Model Community License](LICENSE).** Read Sections III–V and Annex 1 before use, including the authorization requirements for for-profit entities. [Notice](NOTICE) · [Modifications](CHANGES.md)

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
