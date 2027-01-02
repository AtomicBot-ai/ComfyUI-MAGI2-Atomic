# Mini on RTX 5090

[Gallery](../mini/) · [Install](../../docs/INSTALL.md) · [Mini setup](../../docs/MINI.md) · [Image guidance](../../docs/I2V.md) · [Billing](billing.json)

**87.01 seconds from text to MP4** on the first red panda job. The native sampler used a compact 38-expert bank, INT8 expert operations and the same audio and video decoders as the full model. [Mini weights](https://huggingface.co/AtomicChat/MAGI-2-W3A8-38E) are public. The optional step adapters remain separate. The [matched full Q3 and Mini comparison](https://huggingface.co/AtomicChat/MAGI-2-W3A8-38E/blob/main/benchmarks/README.md) in the reel is a separate 16-step sampler experiment.

## Text to video

One RTX 5090, 32,607 MiB, 400 W, Linux, PyTorch 2.11.0+cu128 and [ComfyUI cf82f2a](https://github.com/Comfy-Org/ComfyUI/commit/cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733). All 41 W3A8-38E shards matched the hashes for revision `0b480ead3137ebc0ab5bcd00d0b48dee090ef3f6`. The graph requests 20 GiB GPU cache and 24 GiB host cache including 16 GiB pinned. Seed 42, 640 × 352, 65 frames at 12.5 fps, 44.1 kHz stereo.

| Job | Embedding | Sampler | ComfyUI elapsed | Last reported GPU use |
|---|---|---:|---:|---:|
| [8 steps, no adapter](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-Panda-8.mp4) | Fresh | 57.52 s | 87.01 s | 26.90 GiB |
| [6 steps, late6](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-Panda-6.mp4) | Cached | 37.03 s | 40.62 s | 27.21 GiB |
| First 2 of 8 | Cached | 13.57 s | 14.61 s | 27.15 GiB |
| First 2 of 8, late8 | Cached | 13.49 s | 14.51 s | 27.18 GiB |

The six-step job benefited from a cached text embedding. The elapsed times include different amounts of setup work. The two short probes stop before video decoding. Last reported GPU usage can miss temporary allocations.

[8-step graph](../../examples/Mini_38E_8step.json) · [6-step graph](panda-6step-api.json) · [Probe](../../examples/Mini_38E_probe.json) · [Per-step logs](panda-runs.json)

## Image to video

Both jobs started from the [same generated still](../../examples/inputs/rock-on.png). A Wan2.2 encoder supplied the first latent. The sampler restored its tokens after each step. The decoder and MP4 encoder can change individual pixels. Both jobs used Mini without a LoRA.

| Take | Pixels | Seed | Steps | Anchored tokens | Sampler | Through MP4 | Highest step sample |
|---|---|---:|---:|---:|---:|---:|---:|
| [Rock](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-I2V-10.mp4) | 432 × 768 | 73 | 10 | 1,296 | 100.56 s | 114.14 s | 24.86 GiB |
| [Coast](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-I2V-16.mp4) | 512 × 912 | 2027 | 16 | 1,824 | 256.81 s | 267.54 s | 26.51 GiB |

**Coast** keeps the gesture and board visible. Watch for flicker in the shirt graphic and changes in the fingers. **Rock** pulls the camera back faster and the palm trees change shape. Both wheel sounds have a metallic edge. Resolution, prompt, seed and cache state also changed, so these two takes cannot isolate the effect of step count.

[10-step graph](../../examples/i2v/mini-skater-10.json) · [16-step graph](../../examples/i2v/mini-skater-16.json) · [Step times and hashes](i2v.json)

## Full Q3 and Mini at the same step count

The separate [23-row native study](step-study.csv) uses the 256-expert full W3A8 output at 16 steps as the reference. The transformer shrinks from 214.73 GB to 39.63 GB. The encoder, decoders and runtime memory are additional. Use the [paired videos](../mini/) to judge how much detail survives.

| Scene | Mini steps | Sampler | DINO cosine | RGB SSIM |
|---|---:|---:|---:|---:|
| Panda | 16 | 104.27 s | 0.7647 | 0.3817 |
| Panda | 8 | 52.83 s | 0.7654 | 0.3941 |
| Fern | 16 | 105.03 s | 0.5719 | 0.6772 |
| Fern | 8 | 52.13 s | 0.5680 | 0.6797 |

These four Mini rows used no adapter. The archived jobs used saved embeddings. The reference has no recorded time to MP4. Panda and fern were test scenes. Surf was used for development. Eight steps roughly halved sampling time on the two test scenes, with small changes in similarity to the full output. Two scenes cannot establish equal perceptual quality.

<details>
<summary>How to read the study metrics</summary>

The study scored raw decoded outputs before MP4 compression. DINO averages per-frame ViT-B/16 feature cosine similarity after resizing the shorter side to 224, normalizing RGB and cropping to 400 pixels wide. SSIM uses an 11 × 11 Gaussian window with sigma 1.5 on each RGB channel. Motion compares adjacent frame differences. Stereo audio compares STFT magnitudes at window lengths 512, 2048 and 8192 with quarter-window hops. Motion and spectral similarity use one minus L1 error divided by the summed absolute magnitudes. Higher scores indicate closer agreement with that reference. A different valid composition can score poorly.

The CSV includes six- and eight-step adapter experiments. `full16` is the full reference. `plain` rows use Mini without adapters. Other labels identify experimental variants. Blank values indicate unavailable measurements. The [archived eight-step traces](archived-steps.json) include initial noise hashes and per-step timings.

</details>

## Integration checks and cost

The [portability checks](pr-checks.json) exercised the Python and Triton changes separately from the native sampler. [PR #2](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/pull/2) matched the old NVIDIA implementation and a CPU reference across 8,272,896 BF16 values. [PR #3](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/pull/3) matched the original attention layout across 298,426,368 BF16 values. The packed layout was forced on NVIDIA. Physical AMD hardware remains untested.

The [two rental records](billing.json) cover USD 0.160 for the integration session and USD 0.307 for the skater session. The latter includes four preliminary text-only attempts, both guided clips and setup. These amounts exclude the archived step study.

[All benchmarks](../) · [License](../../LICENSE) · [Notice](../../NOTICE)
