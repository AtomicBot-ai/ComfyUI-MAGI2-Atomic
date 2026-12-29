# RTX 5090 · Q3 development measurements

Four prompts, 60,980 total tokens, seeds 42–45, 640 × 352, no LoRA. Each probe ran only the first two steps of the original 16-step schedule. [All nine early builds and timings](early-steps.csv).

| Build | First step | Step 2 | Max relative L2 after step 2 |
|---|---:|---:|---:|
| Internal grouped Triton | 57.97 s | 43.78 s | Reference |
| First native implementation | 91.07 s | 50.36 s | — |
| BF16 MMA, overlapping attention and reads | 38.85 s | 33.49 s | 0.089% |
| Same with fast RMS | 37.72 s | 32.37 s | 0.129% |

The early CUDA implementation was slower than our own Triton control. Changes to tiling, weight prefetch and cache placement improved step 2. The final early variant took 26.0% less time on that step. Cache budgets varied across these experiments. L2 is the maximum over eight audio and video latent tensors relative to the internal control.

These probes preceded the released INT8 path. Use the [full four-clip comparison](../rtx-5090-q3/) for end-to-end results against the unmodified upstream engine. [Two-step example](../../examples/Q3_probe_2_of_16.json) · [All benchmarks](../)
