# MAGI-2 Mini · W3A8-38E

[Open the ComfyUI workflow](../example_workflows/Mini_Panda_T2V.json) · [API graph](../examples/Mini_38E_8step.json) · [Two-step probe](../examples/Mini_38E_probe.json)

![The five ComfyUI nodes for encoding a prompt, sampling Mini, decoding video and audio, and saving an MP4](mini-38e.png)

[**Download Mini on Hugging Face**](https://huggingface.co/AtomicChat/MAGI-2-W3A8-38E) · [Watch the 15-second reel](https://huggingface.co/AtomicChat/MAGI-2-W3A8-38E/resolve/main/assets/magi-2-mini.mp4) · [All four checkpoints](https://huggingface.co/collections/AtomicChat/magi-2-482b-by-atomic-chat)

Mini stores **38 of 256 experts per head**. The router selects eight for each token. The 39.63 GB checkpoint is public and includes the routing map. The text encoder, decoders and optional step adapters are separate. The workflow loads files from disk. For all 256 experts use the [full Q3 workflow](../example_workflows/Q3_12GB_T2V.json).

[Image to video](I2V.md) · [Hardware settings](HARDWARE.md) · [Clip comparisons](../benchmarks/mini/) · [RTX 5090 logs](../benchmarks/rtx-5090-mini/)

## Run one clip

1. Place this source tree in `ComfyUI/custom_nodes/ComfyUI-MAGI2-Atomic`. Follow the [package or source instructions](INSTALL.md) with the ComfyUI Python environment activated. For a source installation, rebuild both the executable and CUDA library. The v0.1.0 binaries predate Mini. The native sampler requires Linux and NVIDIA CUDA.
2. Install the [companion models](INSTALL.md#companion-models). The graph uses the standalone Qwen W4A8 encoder, its tokenizer, TurboVAED and EAR VAE. If several Qwen encoders are installed, select the W4A8 safetensors file explicitly.
3. From the ComfyUI root, use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) to download and verify Mini. The public checkpoint requires no access request. The commands pin the revision used in testing and include all 45 files in the manifest.

```bash
REPO=AtomicChat/MAGI-2-W3A8-38E
REV=0b480ead3137ebc0ab5bcd00d0b48dee090ef3f6
DIR=models/diffusion_models/magi2_w3a8_38e
hf download "$REPO" --revision "$REV" --local-dir "$DIR" \
  --include 'model-*.safetensors' --include model.safetensors.index.json \
  --include config.json --include route.safetensors --include fit.safetensors \
  --include SHA256SUMS --include LICENSE --include NOTICE
hf download "$REPO" audio_latent_stats.safetensors --revision "$REV" \
  --local-dir models/diffusion_models
(cd "$DIR" && sha256sum --check SHA256SUMS)
```

4. The tested checkpoint revision is `0b480ead3137ebc0ab5bcd00d0b48dee090ef3f6`. Keep all 41 shards, the index, config and route map from one revision in the same folder. The default routing policy uses the mask and slot map. It does not read the optional `fit.safetensors`.
5. Restart ComfyUI. Drag [Mini_Panda_T2V.json](../example_workflows/Mini_Panda_T2V.json) onto the canvas. Check `model = magi2_w3a8_38e` and `engine = Native / INT8 MoE (Q3, Q4)`. Edit the prompt and choose **Run**. The MP4 goes to `output/video/Atomic/`.

The preset uses one prompt, 640 × 352, 12.5 fps, 5 requested seconds, seed 42, eight steps and no LoRA. With temporal alignment the video has 65 frames (5.2 seconds). The sampler returns a JSON report on its second output. Look for `physical_experts_per_head = 38` and `physical = 38` in the native start event.

The cache settings are upper bounds. The preset requests 20 GiB of VRAM and 24 GiB of host RAM, with up to 16 GiB of that RAM pinned. The node reduces the limits based on free memory. For a smaller machine start with one prompt, set both cache limits to `-1` for automatic planning and set pinned memory to `0`. Lower cache limits increase streaming. Model size alone does not determine the minimum VRAM.

## Schedules and optional adapters

| Steps | LoRA menu | Schedule |
|---|---|---|
| 8 | Off or an eight-step Atomic adapter | Every second boundary of the 16-step schedule |
| 6 | Off or a six-step Atomic adapter | Boundaries 0, 2, 4, 8, 12, 14 and 16 |
| 16 | Off | Full schedule for comparison |

Place any matching Atomic step adapter in `models/loras/` and refresh ComfyUI. These optional files are separate from the checkpoint. The loader recognizes `atomic-magi2-38e-velocity-v1` metadata and checks the base model and step count. Each step applies a rank-32 update to the final video projection. The audio projection is unchanged. Set strength to zero for a control with the same schedule. Ordinary projection LoRAs use the existing loader and uniform schedule.

## Check the setup

Use the [probe API graph](../examples/Mini_38E_probe.json) with the [queue example](API.md#queue-a-graph) to run two of eight steps without decoding. The sampler validates the SHA-256 of `route.safetensors` and checks all 576 expert maps. A checksum error means the route file and config must be obtained from the same revision. The INT8 path accepts 4,096 to 125,000 tokens per batch.

The default `reference` router scores 256 slots, masks the removed experts and maps the top eight to physical rows. The optional `ATOMIC_MAGI2_ROUTER=compact` setting scores only the retained 38. Floating-point ties can change the ranking. The CUDA workspace and expert transfers use 38 physical slots in both modes.

Run the following checks after a source build, from the ComfyUI root. The C++ check only needs the routing file and config. You can append an eight-step adapter path and then a six-step adapter path to check the factorized updates.

```bash
NODE=custom_nodes/ComfyUI-MAGI2-Atomic
cmake --build "$NODE/build" --target magi-mini-check
"$NODE/build/magi-mini-check" models/diffusion_models/magi2_w3a8_38e
python -B "$NODE/tests/check_mini.py" "$NODE/build/magi-mini-check"
python -B "$NODE/tests/check_nodes.py"
```

The [six-step run](../benchmarks/rtx-5090-mini/) used a cached text embedding. The two-step adapter probe does not measure eight-step rendering time.

The offline checks cover routing, workspace bounds, schedules, model identification and command construction. A complete CUDA render is a separate test. See the [license](../LICENSE) and [notice](../NOTICE).
