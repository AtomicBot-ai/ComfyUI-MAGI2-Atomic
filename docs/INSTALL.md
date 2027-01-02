# Install Atomic MAGI-2

[Home](../README.md) · [Hardware](HARDWARE.md) · [Workflows](../examples/README.md) · [Troubleshooting](TROUBLESHOOTING.md)

Start from a working [ComfyUI](https://github.com/Comfy-Org/ComfyUI) installation. Run these commands in the **ComfyUI root** with its virtual environment active. Use one of the two installation methods. The extension includes no model weights.

## Linux package

The v0.2.0 package contains the source tree, two input images, editor workflows and native binaries. The image-guided run used Linux x86-64, an RTX 5090 (SM120), Python 3.12, PyTorch 2.11.0+cu128 and [ComfyUI cf82f2a](https://github.com/Comfy-Org/ComfyUI/tree/cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733). Use a source build if your GPU architecture, PyTorch ABI or platform differs. This release has no native Windows, macOS or ROCm binary.

Check your current interpreter first.

```bash
python -c 'import sys, torch; print(sys.executable, torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
```

Stop ComfyUI before changing the extension. Move any existing installation outside `custom_nodes` if you are replacing it with a ZIP. Keep your models, workflows and local changes. Loading two copies can register conflicting node classes.

```bash
set -e
BASE=https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0
ZIP=ComfyUI-MAGI2-Atomic-v0.2.0-Linux-x86_64-SM120-cu128.zip
curl -fLO "$BASE/$ZIP"
curl -fLO "$BASE/SHA256SUMS"
grep -F "  $ZIP" SHA256SUMS | sha256sum --check -
NODE=custom_nodes/ComfyUI-MAGI2-Atomic
test ! -e "$NODE"
unzip -q "$ZIP" -d custom_nodes
chmod +x "$NODE"/build/magi-*
python -m pip install -r "$NODE/requirements.txt"
python -B "$NODE/tests/check_nodes.py"
```

## Build from source

Use a C++20 compiler, CMake 3.24+, CUDA Toolkit 12.8 with nvcc and cuBLAS, OpenSSL and nlohmann-json headers. The development toolkit is separate from PyTorch's CUDA runtime.

```bash
NODE=custom_nodes/ComfyUI-MAGI2-Atomic
git clone --branch v0.2.0 https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic.git "$NODE"
python -m pip install -r "$NODE/requirements.txt"
sudo apt-get install build-essential cmake libssl-dev nlohmann-json3-dev
PYTHON="$(command -v python)" CUDA_HOME=/usr/local/cuda-12.8 ATOMIC_ARCH=120 bash "$NODE/build.sh"
python -B "$NODE/tests/check_nodes.py"
```

`ATOMIC_ARCH=120` targets the GeForce RTX 50 series used here. `86` selects the RTX 3060 compilation target. The recorded 3060 results used a different standalone runner. Check your build with a short [probe](API.md#probe) before a long render.

**Existing Git checkout.** Check `git status` first. On a clean checkout, fetch the tag with `git fetch origin --tags` and select `git switch --detach v0.2.0` inside the node folder. Return to the ComfyUI root, rerun the requirements and build commands, then restart. For a different architecture, configure a fresh build directory. Reusing an old shared library with a new executable can cause a loader error.

## Weights

Pick **one** checkpoint. The sizes below exclude the common assets, workspace and outputs. Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) for the download commands.

| Format | Transformer | In `models/diffusion_models/` | First run |
|---|---:|---|---|
| [Mini W3A8-38E](https://huggingface.co/AtomicChat/MAGI-2-W3A8-38E) | 39.63 GB | `magi2_w3a8_38e/` | [Download and verify Mini](MINI.md#run-one-clip) |
| [Q2 E8P](https://huggingface.co/AtomicChat/MAGI-2-E8P-2bit#how-to-run) | 137.27 GB | `magi2_e8p_2bit.safetensors` | [Labrador](../example_workflows/Q2_Labrador_T2V.json) |
| [Full Q3](https://huggingface.co/AtomicChat/MAGI-2-W3A8#how-to-run) | 214.73 GB | `magi2_w3a8/` | [One clip on 12 GB](../example_workflows/Q3_12GB_T2V.json) |
| [Q4](https://huggingface.co/AtomicChat/MAGI-2-W4A8#how-to-run) | 274.98 GB | `magi2_w4a8/` | [Labrador](../example_workflows/Q4_Labrador_T2V.json) |

For a public full Q3 install, use this pinned revision. For Q2 or Q4 use the download and checksum commands on their linked model cards. E8P and QTIP have different layouts. The Q2 workflow requires E8P.

```bash
REPO=AtomicChat/MAGI-2-W3A8
REV=2476fcfcbb61c291b21a4711d5c9f92535259917
DIR=models/diffusion_models/magi2_w3a8
hf download "$REPO" --revision "$REV" --local-dir "$DIR" \
  --include 'model-*.safetensors' model.safetensors.index.json config.json quantization.json SHA256SUMS LICENSE NOTICE
hf download "$REPO" audio_latent_stats.safetensors --revision "$REV" --local-dir models/diffusion_models
(cd "$DIR" && sha256sum --check SHA256SUMS)
```

Leave the index, config and 41 shards together for Q3 and Q4. Mini has a separate route map. All examples expect `audio_latent_stats.safetensors` directly inside `models/diffusion_models`.

## Companion models

Every graph uses a [W4A8 Qwen encoder](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI), the [Qwen tokenizer](https://huggingface.co/Qwen/Qwen3.5-27B), [TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) and [EAR VAE](https://huggingface.co/earlab/EAR_VAE).

```bash
hf download Alissonerdx/MAGI-2-ComfyUI qwen3.5_27b_w4a8_int.safetensors --local-dir models/text_encoders
hf download Qwen/Qwen3.5-27B --include '*.json' --local-dir models/text_encoders/Qwen3.5-27B
hf download sand-ai/MAGI-2-TurboVAED config.json model.safetensors --local-dir models/vae/turbo_vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir models/vae/ear_vae
```

**Image-to-video** also needs [Wan2.2_VAE.pth](I2V.md#prepare-the-opening-frame). The image encoder and TurboVAED perform different jobs. The former reads a single input image and the latter decodes the finished video.

## First render

Restart ComfyUI. Drag a file from [example_workflows](../example_workflows/) into the editor. Verify the selected model, change the text in **Encode prompt**, then press **Run**. If the encoder menu finds several variants, choose `qwen3.5_27b_w4a8_int.safetensors` explicitly. The **Save MP4** node writes under the ComfyUI output directory using its filename prefix.

The output has 65 frames at 12.5 fps for a five-second request. Keep one prompt until the run succeeds. The [hardware guide](HARDWARE.md) explains how to adjust the three caches. For scripted jobs see [API](API.md).
