# Workflow gallery

[Install](../docs/INSTALL.md) · [I2V guide](../docs/I2V.md) · [API](../docs/API.md) · [16 MP4s and comparisons](../benchmarks/mini/)

Use **Editor** for the ComfyUI canvas. Download the raw JSON and drag it onto the canvas. Use **API** with the [local queue example](../docs/API.md#queue-a-graph). The package also provides editor graphs in `example_workflows/`. [Mini weights](https://huggingface.co/AtomicChat/MAGI-2-W3A8-38E) are public and downloaded separately. All 11 editor files were opened in ComfyUI and compared with the API inputs.

## Text to video

| Scene | Editor | API | Evidence |
|---|---|---|---|
| Red panda in rain · public Q3 | [12 GB preset](../example_workflows/Q3_12GB_T2V.json) | [16 steps](../benchmarks/rtx-5070-q3/workflow.json) | [RTX 5070 MP4](https://raw.githubusercontent.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/main/benchmarks/rtx-5070-q3/red-panda.mp4) |
| Labrador on Mars · public Q2 E8P | [Q2](../example_workflows/Q2_Labrador_T2V.json) | [16 steps](../benchmarks/rtx-5090-single/q2/workflow.json) | [Same-host test](../benchmarks/rtx-5090-single/) |
| Labrador on Mars · public Q3 | [Q3](../example_workflows/Q3_Labrador_T2V.json) | [16 steps](../benchmarks/rtx-5090-single/q3/workflow.json) | [Same-host test](../benchmarks/rtx-5090-single/) |
| Labrador on Mars · public Q4 | [Q4](../example_workflows/Q4_Labrador_T2V.json) | [16 steps](../benchmarks/rtx-5090-single/q4/workflow.json) | [Same-host test](../benchmarks/rtx-5090-single/) |
| Red panda in rain · Mini | [Mini](../example_workflows/Mini_Panda_T2V.json) | [8 steps](Mini_38E_8step.json) | [ComfyUI MP4](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-Panda-8.mp4) |
| Raindrop on a fern · Mini | [Mini](../example_workflows/Mini_Fern_T2V.json) | [8 steps](mini/fern.json) | [Standalone reference](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-3060-Fern-8.mp4) |
| Sunset surf · Mini | [Mini](../example_workflows/Mini_Surf_T2V.json) | [8 steps](mini/surf.json) | [Standalone reference](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-3060-Surf-8.mp4) |

The two nature templates reproduce the archived prompts and seeds in ComfyUI. Their linked videos came from the standalone runner. The Labrador presets inherit large cache limits from a 5090 benchmark. Review [cache sizing](../docs/HARDWARE.md#adjust-the-caches) before using those on a smaller host.

## Image to video

Use one prompt and one input. Copy [rock-on.png](inputs/rock-on.png) or [surf.png](inputs/surf.png) into `ComfyUI/input`. Install the [input VAE](../docs/I2V.md#prepare-the-opening-frame).

| Scene | Editor | API | Result |
|---|---|---|---|
| Skater · close tracking | [Mini 512 × 912](../example_workflows/Mini_Skater_I2V_16step.json) | [16 steps](i2v/mini-skater-16.json) | [MP4](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-I2V-16.mp4) |
| Skater · camera pulls back | [Mini 432 × 768](../example_workflows/Mini_Skater_I2V_10step.json) | [10 steps](i2v/mini-skater-10.json) | [MP4](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-I2V-10.mp4) |
| Breaking wave | [Mini 640 × 352](../example_workflows/Mini_Surf_I2V.json) | [8 steps](i2v/mini-surf.json) | Input template only |
| Skater · public full Q3 | [Q3 352 × 640](../example_workflows/Q3_Skater_I2V.json) | [16 steps](i2v/q3-skater.json) | Experimental template only |

## Batches and short tests

Use [four Q3 prompts](Q3_16step_INT8_MoE.json) to exercise cross-clip expert batching. For a short test, queue the [Mini probe](Mini_38E_probe.json), [Q3 probe](Q3_probe_INT8_MoE.json), [Q4 probe](Q4_probe_INT8_MoE.json) or [E8P probe](Q2_probe_E8P_fused.json). These return metrics without rendering a video. Legacy Q1 and alternative kernel presets are experimental. A model entry in a menu does not install its weights.
