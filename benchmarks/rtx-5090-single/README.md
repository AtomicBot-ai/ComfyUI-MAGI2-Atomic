# RTX 5090 · one prompt to one MP4

A yellow Labrador on Mars, seed **45**. Each row is one complete graph on the same RTX 5090, with 16 Euler steps, no LoRA and no step reuse. Each MP4 has 65 frames at 640 × 352, 12.5 fps, and 5.2 seconds of 44.1 kHz stereo audio.

[All metrics CSV](comparison.csv) · [Every step CSV](steps.csv) · [File checksums](SHA256SUMS) · [Hardware](../rtx-5090-q3/#hardware-and-limits) · [Four-prompt benchmark](../rtx-5090-q3/)

| Checkpoint | Size | Native path | Sampler | Through MP4 | Peak GPU | Peak RSS | Expert reads | Graph cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| [Q3 · W3A8](q3/) | 214.73 GB | INT8 MoE | 157.64 s | **2m 49s** | 22.75 GiB | 155.60 GiB | 746.57 GB | USD 0.068 |

**Graph cost** is elapsed time at USD 1.4522/h. It excludes rental setup, weight downloads, network charges, failed attempts and idle time. GPU memory and summed process RSS are sampled once per second. RSS can count shared pages more than once. Expert reads count direct storage I/O for routed weights only. Sizes and disk traffic use decimal GB.

## Video and evidence

| Run | Stereo video | Reproduce | Measurement | Events | Telemetry |
|---|---|---|---|---|---|
| Q3 | [Watch MP4](https://raw.githubusercontent.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/main/benchmarks/rtx-5090-single/q3/labrador.mp4) | [API graph](q3/workflow.json) | [Timings and hashes](q3/metrics.json) | [16 steps](q3/sampler.json) | [1 Hz](q3/telemetry.csv) |

## Timing breakdown in seconds

| Run | Text | First step | Median steps 2–16 | Sum of 16 | Decode | Export and other | Full graph |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q3 | 7.36 | 28.75 | 8.11 | 150.44 | 3.61 | 0.37 | 168.98 |

The sampler includes process startup, 16 steps and returning the two latent tensors. The continuous graph timer also includes text encoding, both decoders, export and measurement copies. Network downloads, compilation and ComfyUI startup are outside the timer.

## Protocol

> A yellow Labrador retriever wearing a tiny astronaut helmet bounds across a red Martian desert at sunset, kicking up dust, then sits and tilts its head at the camera. Low tracking shot, warm rim light, soft wind and playful breathing. No speech or music.

We checked the Qwen conditioning and both initial noise hashes against the Q3 reference. All runs request 14 GiB of VRAM and 144 GiB of pinned host cache. The recorded cache settings and head counts are in each sampler report. The RTX 5090 had a 400 W power limit, PCIe 5.0 ×16, a Ryzen 9 9950X, 178.8 GiB of available host RAM and NVMe storage.

Q3 ran while the first Q4 shards were downloading. An earlier Q3 attempt stopped in the measurement script after sampling, before MP4 export. We report the complete retry.

One seed per checkpoint shows what happened for this prompt. No claim of average speed, visual equivalence or audio quality follows from a single draw. The **4.83×** result belongs to the separate [Q3 engine comparison](../rtx-5090-q3/).

[All benchmarks](../) · [License](../../LICENSE) · [Notice](../../NOTICE)
