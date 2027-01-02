# GPU, RAM and disk guide

[Install](INSTALL.md) · [Examples](../examples/README.md) · [Benchmarks](../benchmarks/) · [Troubleshooting](TROUBLESHOOTING.md)

A 12 GB card can run a model larger than VRAM because only part of the expert bank stays on the GPU. The working set also includes activations, text features, workspaces, decoder buffers and OS file cache. Use these measured configurations as starting points. They do not establish hardware minima.

## Measured configurations

| GPU | Runtime and model | GPU / host / pinned expert cache | Observed device memory | Host measurement | Result |
|---|---|---|---:|---|---|
| RTX 3060 12 GB | Standalone Mini, low memory | 4.75 / 0 / 0 GiB | 9.90 GiB | ≤9.32 GiB sampled cgroup, three T2V jobs | [5m 42s mean](../benchmarks/rtx-3060-mini/) |
| RTX 3060 12 GB | Standalone Mini, large cache | 2.75 / 27 / 26 GiB | 7.92 GiB | Up to 63.97 GiB process RSS | [5m 17s mean](../benchmarks/rtx-3060-mini/) |
| RTX 5070 12 GB | ComfyUI, full Q3 | 0 / 12 / 12 GiB | 7.80 GiB | 27.12 GB during the graph, 46.63 GB setup | [11m 23s](../benchmarks/rtx-5070-q3/) |
| RTX 5090 32 GB | ComfyUI, Mini, 640 × 352 | 20 / 24 / 16 GiB requested | 26.90 GiB last report | No peak RSS in this record | [1m 27s](../benchmarks/rtx-5090-mini/) |
| RTX 5090 32 GB | ComfyUI, Mini, 512 × 912 I2V | 20 / 24 / 16 GiB requested | 26.51 GiB at step boundaries | 88.25 GiB container limit | [4m 28s](../benchmarks/rtx-5090-mini/#image-to-video) |
| RTX 5090 32 GB | ComfyUI, full Q3, four clips | 14 / 144 / 144 GiB | 26.72 GiB | 155.47 GiB RSS, 178.8 GiB available | [6m 44s total](../benchmarks/rtx-5090-q3/) |

The 3060 runs used a standalone SM86 executable with a native encoder and special file-cache management. They are hardware evidence for Mini. The Linux ComfyUI ZIP targets **SM120**. Build from source for SM86 and measure your setup separately. The 5070 record is the original full 256-expert Q3 model. We have no measured Mini ComfyUI run for that card.

## Storage

| Checkpoint | Transformer only | Practical planning |
|---|---:|---|
| Mini W3A8-38E | 39.63 GB | Keep all 41 shards and the matching route map together. |
| Q2 E8P | 137.27 GB | One E8P file. Use the Q2 E8P graph. |
| Q3 W3A8 | 214.73 GB | The full 5070 setup used approximately 234 GB including companions. |
| Q4 W4A8 | 274.98 GB | Allow additional room for the common assets and cache. |

Reserve space for the [common assets](INSTALL.md#companion-models), download cache and outputs. The standalone 3060 T2V set occupied about 58.92 GB. ComfyUI I2V adds a separate Wan2.2 VAE checkpoint of about 2.8 GB. Streaming may reread the same files many times. The recorded **252.5 GB** per 3060 clip and **3.11 TB** per 5070 clip are cumulative reads, not free-space requirements.

## Adjust the caches

1. Start with one prompt, 640 × 352, 12.5 fps, five seconds. Use the 5070 preset only with the full Q3 checkpoint. For an unmeasured Mini machine begin with automatic cache limits and no extra pinned cache.
2. Set `vram_cache_gib` or `ram_cache_gib` to `-1` for automatic sizing. Zero disables that expert cache. Positive values are ceilings and may be reduced by the planner. Pinned memory is a subset of the host cache.
3. For an allocation failure, reduce the GPU cache first and measure the stage that failed. For host memory pressure, reduce the host and pinned caches. On slow storage, raise the host cache only if RAM remains available through decoding.
4. [Probe the first two steps](API.md#probe), then test one complete MP4. A probe cannot establish decoder peak memory. Increase duration or batch size last.

Read `report_json` for effective cache sizes. Each step reports the number of GPU and RAM heads, physical disk reads, host-to-device bytes and device use. GPU allocator samples, process RSS and cgroup memory answer different questions. See [the measurement notes](../benchmarks/README.md).
