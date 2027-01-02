# Compare Mini and full Q3

[**Download the offline comparison gallery**](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-v0.2.0-Gallery.zip) · [Individual MP4s](#all-16-videos) · [Editor workflows](../../examples/README.md) · [Clip metadata and SHA-256](clips.json)

[![Sample sequence from the release](../../docs/mini-preview.gif)](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-v0.2.0-Gallery.zip)

Extract the complete ZIP and open **index.html** in a browser with H.264 and AAC support. Pick one of nine pairs or select any two clips. Pause and advance frame by frame, then switch the audio between sides. The viewer runs locally without a GPU, a model download or a server. The preview above is silent. The files below contain the original stereo audio.

## What to compare

| Question | Left | Right | What to watch |
|---|---|---|---|
| What changes at 38 experts? | [Full Q3 · 16](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Full-Q3-Study-Panda-16.mp4) | [Mini · 16](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-Study-Panda-16.mp4) | Face, rain, motion and footsteps at the same seed |
| Does the background stay consistent? | [Full Q3 · 16](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Full-Q3-Study-Fern-16.mp4) | [Mini · 16](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-Study-Fern-16.mp4) | Focus, leaf texture and droplet shape |
| What changes at eight steps? | [Mini · 16](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-Study-Fern-16.mp4) | [Mini · 8](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-Study-Fern-8.mp4) | Same scene and model, no adapter |
| How does the opening image guide motion? | [Skater · 10](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-I2V-10.mp4) | [Skater · 16](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-I2V-16.mp4) | Same [first image](../../examples/inputs/rock-on.png), different camera direction, seed and resolution |
| What did the 12 GB card produce? | [Standalone 3060 · 8](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-3060-Surf-8.mp4) | [Archived 5090 · 8](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-Study-Surf-8.mp4) | Same initial noise, different encoders and cache state |

The 39.63 GB Mini transformer uses **175.10 GB less disk space** than the 214.73 GB full Q3 transformer. Explore both 16-step pairs before drawing conclusions about detail. The surf reference has 16 steps and its Mini samples have eight. Both model size and schedule changed there.

## All 16 videos

Each download is a 5.2-second H.264 MP4 with 65 frames at 12.5 fps and 44.1 kHz stereo AAC. The table shows recorded sampler and end-to-end times separately. A dash means that timing was unavailable.

| Scene | Runtime | Model and setting | Pixels | Seed | Sampler | To MP4 |
|---|---|---|---:|---:|---:|---:|
| [Skateboard · 16 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-I2V-16.mp4) | ComfyUI · RTX 5090 | Mini · Image to video | 512 × 912 | 2027 | 256.81 s | 267.54 s |
| [Skateboard · 10 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-I2V-10.mp4) | ComfyUI · RTX 5090 | Mini · Image to video | 432 × 768 | 73 | 100.56 s | 114.14 s |
| [Skateboard · 8 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-3060-I2V-8.mp4) | Standalone · RTX 3060 | Mini · Image to video | 352 × 640 | 2027 | 310.87 s | 346.18 s |
| [Red panda · 8 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-Panda-8.mp4) | ComfyUI · RTX 5090 | Mini · No adapter | 640 × 352 | 42 | 57.52 s | 87.01 s |
| [Red panda · 6 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-Panda-6.mp4) | ComfyUI · RTX 5090 | Mini · Six-step LoRA | 640 × 352 | 42 | 37.03 s | 40.62 s |
| [Red panda · 8 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-3060-Panda-8.mp4) | Standalone · RTX 3060 | Mini · Low memory | 640 × 352 | 42 | 307.52 s | 341.61 s |
| [Red panda · 8 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-Study-Panda-8.mp4) | Archived · RTX 5090 | Mini · no adapter | 640 × 352 | 42 | 52.83 s | — |
| [Red panda · 16 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Full-Q3-Study-Panda-16.mp4) | Archived reference | Full Q3 | 640 × 352 | 42 | — | — |
| [Red panda · 16 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-Study-Panda-16.mp4) | Archived · RTX 5090 | Mini · no adapter | 640 × 352 | 42 | 104.27 s | — |
| [Dewdrop · 8 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-3060-Fern-8.mp4) | Standalone · RTX 3060 | Mini · Low memory | 640 × 352 | 1603 | 307.70 s | 341.96 s |
| [Dewdrop · 8 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-Study-Fern-8.mp4) | Archived · RTX 5090 | Mini · no adapter | 640 × 352 | 1603 | 52.13 s | — |
| [Dewdrop · 16 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Full-Q3-Study-Fern-16.mp4) | Archived reference | Full Q3 | 640 × 352 | 1603 | — | — |
| [Dewdrop · 16 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-Study-Fern-16.mp4) | Archived · RTX 5090 | Mini · no adapter | 640 × 352 | 1603 | 105.03 s | — |
| [Sunset surf · 8 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-3060-Surf-8.mp4) | Standalone · RTX 3060 | Mini · Low memory | 640 × 352 | 1602 | 306.98 s | 341.44 s |
| [Sunset surf · 8 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-Study-Surf-8.mp4) | Archived · RTX 5090 | Mini · no adapter | 640 × 352 | 1602 | 51.90 s | — |
| [Sunset surf · 16 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Full-Q3-Study-Surf-16.mp4) | Archived reference | Full Q3 | 640 × 352 | 1602 | — | — |

Only the two RTX 5090 skater takes and the RTX 3060 skater used an input image. The [I2V guide](../../docs/I2V.md) includes the source image and ComfyUI settings. The 3060 uses a separate standalone engine. The red panda six-step run uses a private adapter and a cached text embedding.

## Verify the files

From the repository root, run `python -B benchmarks/verify_mini.py` to check the logs, tables and manifest. To compare all 16 MP4 hashes, pass the path to the extracted `clips` directory.

```bash
python -B benchmarks/verify_mini.py /path/to/gallery/clips
```

[3060 logs](../rtx-3060-mini/) · [5090 logs and metrics](../rtx-5090-mini/) · [Full Q3 on 5070](../rtx-5070-q3/) · [All benchmarks](../) · [License](../../LICENSE) · [Notice](../../NOTICE)
