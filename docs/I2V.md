# Image to video

[Home](../README.md) · [Installation](INSTALL.md) · [Gallery](../benchmarks/mini/) · [All workflows](../examples/README.md)

**Image-to-video (I2V)** starts with a picture and a prompt describing the next few seconds. In the example below, an older skater holds a rock-on sign as the camera moves. The picture specifies his face, hand and stance. MAGI-2 generates motion and a stereo soundtrack.

[Opening image](../examples/inputs/rock-on.png) · [16 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-I2V-16.mp4) · [10 steps](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-5090-I2V-10.mp4) · [Compare offline](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-v0.2.0-Gallery.zip)

![ComfyUI editor with Load Image feeding the optional first_frame port of the Mini sampler](mini-i2v.png)

## Prepare the opening frame

Install [the node and companion models](INSTALL.md) and choose an Atomic W3A8 checkpoint. The two measured ComfyUI runs used [Mini](MINI.md). The [public full Q3 template](../example_workflows/Q3_Skater_I2V.json) uses the same native first-frame mechanism. It passed editor and API checks. No full Q3 image-guided GPU time is reported.

From the ComfyUI root, download only the input VAE and copy the example images if those filenames are free.

```bash
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
  --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e --local-dir models/vae
echo '20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36  models/vae/Wan2.2_VAE.pth' | sha256sum -c -
mkdir -p input
cp -n custom_nodes/ComfyUI-MAGI2-Atomic/examples/inputs/*.png input/
```

1. Restart ComfyUI and drag one of the editor graphs below onto the canvas. For your own photo, use **choose file to upload** on the opening frame node.
2. Connect `Load Image → IMAGE` to `AtomicMagi2Sampler → first_frame`. Leave the mask unconnected. Select **Native / INT8 MoE (Q3, Q4)**. Image guidance currently accepts Mini and full Q3 only.
3. Enter one prompt. Describe camera motion, the subject's action and ambient sound. Keep the output aspect ratio close to the source. The VAE center-crops before resizing. A hand close to the edge can be cropped out.
4. Choose **Run**. The first-frame event should appear before the native sampler's start event. Look in the output directory using the **Save MP4** prefix.

## Choose a shot

| Editor | API | What to look for |
|---|---|---|
| [Skater · Mini · 512 × 912](../example_workflows/Mini_Skater_I2V_16step.json) | [16 steps, seed 2027](../examples/i2v/mini-skater-16.json) | Close tracking, steady hand shape. The shirt emblem starts to glow. |
| [Skater · Mini · 432 × 768](../example_workflows/Mini_Skater_I2V_10step.json) | [10 steps, seed 73](../examples/i2v/mini-skater-10.json) | Wider pullback. The palm trees blur and change shape. |
| [Surf · Mini · 640 × 352](../example_workflows/Mini_Surf_I2V.json) | [8 steps, seed 1602](../examples/i2v/mini-surf.json) | Animate [a wave still](../examples/inputs/surf.png). This is a template, with no measured I2V output. |
| [Skater · full Q3 · 352 × 640](../example_workflows/Q3_Skater_I2V.json) | [16 steps, seed 2027](../examples/i2v/q3-skater.json) | Public checkpoint, automatic caches. Validate memory on your GPU. |

The two Mini skater runs change text, seed, resolution and step count. The [8-step 3060 take](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-3060-I2V-8.mp4) used a separate [standalone engine](../benchmarks/rtx-3060-mini/) with the same picture, prompt and seed as the 16-step shot.

## How the image is used

The input accepts a single RGB image and one prompt. The skater still was generated with OpenAI ImageGen. The wave input is frame zero of [a text-only Mini render](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/releases/download/v0.2.0/MAGI-2-Mini-Study-Surf-8.mp4). All motion and sound in the example MP4s came from MAGI-2.

Wan2.2 encodes the image to a latent of shape `[48, 1, height/16, width/16]`. The native sampler sets the first frame's token times to zero and restores that latent after each Euler update. The Python adapter checks that the returned opening latent is exactly equal to the one it sent. Decoding and H.264 compression can change the pixels. Later frames can still drift.

To switch to text-only generation, disconnect `first_frame` and queue a new prompt. Wan2.2 is optional for text-only graphs.
