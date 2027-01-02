# Mini on an RTX 3060 with 12 GB

**5m 42s on average from prompt to MP4** with 9.90 GiB observed VRAM and at most 9.32 GiB sampled container memory across three text prompts. This was the standalone `sd-magi2` SM86 runner. Its native encoder and file-cache controls differ from ComfyUI. The release ZIP targets SM120.

[Watch all three pairs](../mini/) · [Matched timings](matched.csv) · [10 runs](runs.csv) · [Prompts and hashes](runs.json) · [Event logs](events.json) · [Hardware guide](../../docs/HARDWARE.md)

## Two memory profiles

We rendered each prompt once per profile with the 39.63 GB W3A8-38E transformer, 8 steps, no adapter, 640 × 352, 65 frames at 12.5 fps and 44.1 kHz stereo. The profiles produced **byte-identical MP4s on all three prompts**. The final latents matched too.

| Scene and seed | Large cache to MP4 | Low memory to MP4 | Low memory sampler | Container peak | Process reads |
|---|---:|---:|---:|---:|---:|
| [Red panda · 42](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-3060-Panda-8.mp4) | 325.27 s | 341.61 s | 307.52 s | 9.32 GiB | 252.47 GB |
| [Dewdrop · 1603](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-3060-Fern-8.mp4) | 312.96 s | 341.96 s | 307.70 s | 9.10 GiB | 252.50 GB |
| [Surf · 1602](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-3060-Surf-8.mp4) | 311.30 s | 341.44 s | 306.98 s | 9.09 GiB | 252.50 GB |
| **Mean** | **316.51 s** | **341.67 s** | **307.40 s** | | **252.49 GB** |

| Cache allocation | Large cache | Low memory |
|---|---:|---:|
| GPU experts | 2.75 GiB | 4.75 GiB |
| Host experts, including pinned part | 27 GiB | 0 GiB |
| Pinned part | 26 GiB | 0 GiB |
| Highest process RSS | 63.97 GiB | 8.01 GiB |
| Highest sampled VRAM | 7.92 GiB | 9.90 GiB |
| Mean sampler | 289.58 s | 307.40 s |

The low-memory runner reads expert weights directly, tiles dense projections and allows Linux to retain pages from the first 28 layer shards. Each run began with a cold file cache. Linux process I/O counts repeated reads. The text-to-video assets themselves occupy about 58.92 GB. In the logs, the suffix `16` denotes the desktop RAM target. Every run used eight steps.

## Comparison with archived RTX 5090 samples

The [archived 5090 logs](../rtx-5090-mini/archived-steps.json) match the prompts, seeds and initial audio and video noise hashes. The 3060 re-encoded the prompts with feature cosine similarities of 0.9981–0.9995 against the saved inputs. The 5090 used saved embeddings and a warm cache with zero reported reads. Its mean sampling time was **52.29 s**, compared with **307.40 s** for the low-memory 3060. The 5.88× ratio of means includes these cache and execution differences. Only sampler times are available for the archived 5090 jobs.

## Image guidance

[Opening image](../../examples/inputs/rock-on.png) → [Skater MP4](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-3060-I2V-8.mp4) · [Compare with both ComfyUI takes](../mini/)

The `skater4` job used a native Wan2.2 VAE, seed 2027, 352 × 640 and eight steps. Encoding the first frame took 0.88 s. The sampler preserved its latent and took 310.87 s. The complete MP4 took **346.18 s**. Peak samples reached 9.92 GiB VRAM and 9.64 GiB container memory. The other three skater jobs used text prompts and different seeds. They are excluded from the matched averages.

## Measurement and cost

- **Machine.** RTX 3060, 170 W, PCIe 4.0 ×16. Linux x86-64 on a shared EPYC 7502P host with 15.36 CPU equivalents. CUDA 12.8, LibTorch 2.11.0+cu128 and FFmpeg 6.1.1.
- **Timing.** The runner timed text encoding through MP4 creation. Process launch, transfers to the machine, setup and optional enhancement are excluded. The CSV includes separate wall time and enhancement fields.
- **Memory.** The kernel limit was 120.74 GiB. A userspace monitor watched cgroup v2 memory including file cache and FFmpeg, with a 12 GiB stop threshold and a swap guard. The three low-memory text runs had zero swap and a maximum 41 ms gap between samples. Device sampling every 200 ms may miss short peaks. A physical 16 GB desktop remains unverified.
- **[Whole rental](billing.json).** USD 0.422 for setup and the ten jobs. GPU USD 0.122, disk USD 0.028 and traffic USD 0.272. Transfer charges dominated this short rental.

[All benchmarks](../) · [License](../../LICENSE) · [Notice](../../NOTICE)
