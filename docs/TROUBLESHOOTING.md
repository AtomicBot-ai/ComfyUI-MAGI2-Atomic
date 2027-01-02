# Troubleshooting

[Install](INSTALL.md) · [Node reference](API.md) · [Hardware](HARDWARE.md) · [Open an issue](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/issues)

| Symptom | Check first |
|---|---|
| An empty graph or missing nodes | Load an [editor template](../example_workflows/). Check the startup log for this extension's import error. Install requirements in the Python environment that runs ComfyUI. Keep one copy of the node. |
| The graph opens but the model is missing | Menu defaults allow workflows to open before weights are installed. Check the directory and filenames in [Weights](INSTALL.md#weights), then restart. |
| Mini gives a 401 or 404 | [Mini](https://huggingface.co/AtomicChat/MAGI-2-W3A8-38E) is public. Verify the repository ID, revision and filename. Try the [download commands](MINI.md#run-one-clip) without stale credentials or a third-party mirror. The GitHub archive contains the engine and workflows. |
| Mini route or bank validation fails | Keep all 41 Mini shards, config, index and `route.safetensors` from one revision. A different checkpoint's route map can select the wrong experts. |
| Missing `magi-denoise` or image guidance event | Install the v0.2.0 binaries or [rebuild](INSTALL.md#build-from-source) both the executable and CUDA library. Check execute permissions. |
| No kernel image, undefined symbol or missing LibTorch library | Check SM, OS, PyTorch ABI and CUDA runtime. The prebuilt package is Linux x86-64 SM120. Use the same PyTorch installation for CMake and ComfyUI. |
| Missing opening frame or VAE | Copy the input to the server's input folder. Verify `models/vae/Wan2.2_VAE.pth`. Use one RGB image and one prompt. Disconnect the port for text-only rendering. |
| Output dimensions cropped the subject | Match the aspect ratio before queuing. The image encoder crops centrally and resizes to the requested dimensions. |
| First step runs slowly | Initial disk reads, library loading and setup affect the first step. Inspect step 2 and `read_bytes`. A saved prompt embedding also changes end-to-end timing. |
| Host or GPU memory pressure | Use [one prompt and smaller caches](HARDWARE.md#adjust-the-caches). Pinning consumes host RAM. Reduce the token count if needed. If decode fails, try a smaller video tile. |
| Sampler reports fewer than 4,096 tokens | INT8 requires enough tokens to populate the grouped kernels. Return to 640 × 352 and five seconds before changing the schedule. |
| No MP4 after a successful probe | The probe intentionally stops early. Replace it with a full sampler graph and keep Decode, Create Video and Save Video connected. |
| No sound | Verify EAR VAE, the audio normalization file and the audio connection to Create Video. The offline comparison starts muted. |

For a useful bug report, include the node revision, GPU, OS, PyTorch and CUDA versions, selected engine, checkpoint revision, cache settings, dimensions, fps and whether a first frame was connected. Share a small anonymized graph and the relevant error. Remove access tokens, private URLs, user paths, private images and personal prompts.
