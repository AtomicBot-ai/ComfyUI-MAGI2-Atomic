# Changes from MAGI-2-ComfyUI

Independent work by Atomic Chat, based on [alisson-anjos/MAGI-2-ComfyUI at 7ffebb5](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/7ffebb578eb8de1669a228dcb903f0e00fa1f81a) and [Sand AI MAGI-2](https://github.com/SandAI-org/MAGI-2). The comparison target was a different upstream revision. See the [benchmark](benchmarks/rtx-5090-q3/).

The fork changes node registration, model loading and batch execution. Atomic adds a C++/CUDA denoiser, INT8 expert operations, weight transfers, a separate encoder worker, API examples and tests. The original agreement and attribution accompany the snapshot in [LICENSE](LICENSE) and [NOTICE](NOTICE).

## v0.2.0 · Mini W3A8-38E and image guidance

The [Mini sampler](docs/MINI.md) reads compact expert banks and validates the checkpoint routing map. The native backend supports both 38- and 256-expert storage, with optional six- and eight-step video adapters for Mini. The original full-bank CUDA entry points remain available.

- Added [image-to-video](docs/I2V.md) with one starting image, a Wan2.2 VAE and a first-frame latent held across sampling steps. The Mini path was measured on RTX 5090. The full Q3 image workflow is experimental.
- Added [11 editor workflows](examples/README.md), matching API graphs, two input images, CPU reference tests and a [16-clip release gallery](benchmarks/mini/).
- Documented [measured hardware profiles](docs/HARDWARE.md), cache settings and per-stage memory usage. Added checks for benchmark records and downloadable files.
- Included [@tobitege](https://github.com/tobitege)'s portable Triton expert decoding and HIP attention layout changes from [#2](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/pull/2) and [#3](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/pull/3).

Upgrade the Python files, executable and shared library together. [Installation and upgrade instructions](docs/INSTALL.md).

## Modified files

- `.gitignore`
- `README.md`
- `__init__.py`
- `backend/attention.py`
- `backend/moe_blackwell.py`
- `backend/native/licenses/THIRD_PARTY_LICENSES.md` (relative links)
- `backend/pipeline.py`
- `backend/w4a8_ops.py`
- `nodes.py`

## Files added by this distribution

<details>
<summary>Source, documentation, workflows and evidence</summary>

- `CHANGES.md`
- `CONTRIBUTING.md`
- `backend/cuda_rotation.py`
- `backend/fast_rotation.py`
- `backend/moe_binary.py`
- `backend/moe_blackwell.py`
- `backend/rotate256.cu`
- `backend/trace.py`
- `benchmarks/README.md`
- `benchmarks/mini/README.md`
- `benchmarks/mini/clips.json`
- `benchmarks/previous-runs/README.md`
- `benchmarks/previous-runs/metrics.json`
- `benchmarks/rtx-3060-mini/README.md`
- `benchmarks/rtx-3060-mini/billing.json`
- `benchmarks/rtx-3060-mini/events.json`
- `benchmarks/rtx-3060-mini/matched.csv`
- `benchmarks/rtx-3060-mini/runs.csv`
- `benchmarks/rtx-3060-mini/runs.json`
- `benchmarks/rtx-5070-q3/README.md`
- `benchmarks/rtx-5070-q3/engine-sha256.txt`
- `benchmarks/rtx-5070-q3/metrics.json`
- `benchmarks/rtx-5070-q3/red-panda.mp4`
- `benchmarks/rtx-5070-q3/stage-stats.csv`
- `benchmarks/rtx-5070-q3/steps.csv`
- `benchmarks/rtx-5070-q3/telemetry.csv`
- `benchmarks/rtx-5070-q3/text_comparison.json`
- `benchmarks/rtx-5070-q3/workflow.json`
- `benchmarks/rtx-5090-mini/README.md`
- `benchmarks/rtx-5090-mini/archived-steps.json`
- `benchmarks/rtx-5090-mini/billing.json`
- `benchmarks/rtx-5090-mini/i2v.json`
- `benchmarks/rtx-5090-mini/panda-6step-api.json`
- `benchmarks/rtx-5090-mini/panda-runs.json`
- `benchmarks/rtx-5090-mini/pr-checks.json`
- `benchmarks/rtx-5090-mini/step-study.csv`
- `benchmarks/rtx-5090-probes/README.md`
- `benchmarks/rtx-5090-probes/SHA256SUMS`
- `benchmarks/rtx-5090-probes/configurations.json`
- `benchmarks/rtx-5090-probes/early-steps.csv`
- `benchmarks/rtx-5090-probes/kernels.csv`
- `benchmarks/rtx-5090-probes/probes.csv`
- `benchmarks/rtx-5090-probes/q3-final.json`
- `benchmarks/rtx-5090-q3/README.md`
- `benchmarks/rtx-5090-q3/alisson-equivalent-settings.json`
- `benchmarks/rtx-5090-q3/atomic-api.json`
- `benchmarks/rtx-5090-q3/atomic-sampler.json`
- `benchmarks/rtx-5090-q3/atomic-telemetry.csv`
- `benchmarks/rtx-5090-q3/input-checks.json`
- `benchmarks/rtx-5090-q3/metrics.json`
- `benchmarks/rtx-5090-q3/sfw_batch.txt`
- `benchmarks/rtx-5090-q3/steps.csv`
- `benchmarks/rtx-5090-q3/upstream-sources.json`
- `benchmarks/rtx-5090-q3/upstream-telemetry.csv`
- `benchmarks/rtx-5090-q3/weights-sha256.txt`
- `benchmarks/rtx-5090-quality/README.md`
- `benchmarks/rtx-5090-quality/SHA256SUMS`
- `benchmarks/rtx-5090-quality/export_scores.py`
- `benchmarks/rtx-5090-quality/frames.csv`
- `benchmarks/rtx-5090-quality/measured.json`
- `benchmarks/rtx-5090-quality/quality.svg`
- `benchmarks/rtx-5090-quality/quality_eval.py`
- `benchmarks/rtx-5090-quality/requirements.txt`
- `benchmarks/rtx-5090-quality/summary.csv`
- `benchmarks/rtx-5090-single/README.md`
- `benchmarks/rtx-5090-single/SHA256SUMS`
- `benchmarks/rtx-5090-single/assets/UncutSans-LICENSE.txt`
- `benchmarks/rtx-5090-single/assets/UncutSans-Variable.woff2`
- `benchmarks/rtx-5090-single/assets/atomic-logo.webp`
- `benchmarks/rtx-5090-single/compare_media.py`
- `benchmarks/rtx-5090-single/comparison.csv`
- `benchmarks/rtx-5090-single/index.html`
- `benchmarks/rtx-5090-single/q2/labrador.mp4`
- `benchmarks/rtx-5090-single/q2/metrics.json`
- `benchmarks/rtx-5090-single/q2/sampler.json`
- `benchmarks/rtx-5090-single/q2/telemetry.csv`
- `benchmarks/rtx-5090-single/q2/workflow.json`
- `benchmarks/rtx-5090-single/q3/labrador.mp4`
- `benchmarks/rtx-5090-single/q3/metrics.json`
- `benchmarks/rtx-5090-single/q3/sampler.json`
- `benchmarks/rtx-5090-single/q3/telemetry.csv`
- `benchmarks/rtx-5090-single/q3/workflow.json`
- `benchmarks/rtx-5090-single/q4/labrador.mp4`
- `benchmarks/rtx-5090-single/q4/metrics.json`
- `benchmarks/rtx-5090-single/q4/sampler.json`
- `benchmarks/rtx-5090-single/q4/telemetry.csv`
- `benchmarks/rtx-5090-single/q4/workflow.json`
- `benchmarks/rtx-5090-single/similarity.json`
- `benchmarks/rtx-5090-single/steps.csv`
- `benchmarks/verify.py`
- `benchmarks/verify_mini.py`
- `build.sh`
- `docs/API.md`
- `docs/HARDWARE.md`
- `docs/I2V.md`
- `docs/INSTALL.md`
- `docs/MINI.md`
- `docs/TROUBLESHOOTING.md`
- `docs/benchmark.jpg`
- `docs/logo.png`
- `docs/mini-38e.png`
- `docs/mini-i2v.png`
- `docs/mini-preview.gif`
- `docs/single-clip-comparison.jpg`
- `encoder_worker.py`
- `example_workflows/Mini_Fern_T2V.json`
- `example_workflows/Mini_Panda_T2V.json`
- `example_workflows/Mini_Skater_I2V_10step.json`
- `example_workflows/Mini_Skater_I2V_16step.json`
- `example_workflows/Mini_Surf_I2V.json`
- `example_workflows/Mini_Surf_T2V.json`
- `example_workflows/Q2_Labrador_T2V.json`
- `example_workflows/Q3_12GB_T2V.json`
- `example_workflows/Q3_Labrador_T2V.json`
- `example_workflows/Q3_Skater_I2V.json`
- `example_workflows/Q4_Labrador_T2V.json`
- `examples/Mini_38E_8step.json`
- `examples/Mini_38E_probe.json`
- `examples/Q1_16step_native.json`
- `examples/Q1_16step_triton.json`
- `examples/Q2_16step_E8P_fused.json`
- `examples/Q2_E8P_6step_DMD2_native.json`
- `examples/Q2_E8P_6step_DMD2_triton.json`
- `examples/Q2_probe_E8P_fused.json`
- `examples/Q3_16step_INT8_MoE.json`
- `examples/Q3_16step_native.json`
- `examples/Q3_16step_triton.json`
- `examples/Q3_probe_2_of_16.json`
- `examples/Q3_probe_INT8_MoE.json`
- `examples/Q4_16step_INT8_MoE.json`
- `examples/Q4_16step_native.json`
- `examples/Q4_16step_triton.json`
- `examples/Q4_probe_INT8_MoE.json`
- `examples/README.md`
- `examples/i2v/mini-skater-10.json`
- `examples/i2v/mini-skater-16.json`
- `examples/i2v/mini-surf.json`
- `examples/i2v/q3-skater.json`
- `examples/inputs/rock-on.png`
- `examples/inputs/surf.png`
- `examples/mini/fern.json`
- `examples/mini/surf.json`
- `native/CMakeLists.txt`
- `native/adapter.hpp`
- `native/batched.cuh`
- `native/denoise.cpp`
- `native/experts.cu`
- `native/experts.hpp`
- `native/main.cu`
- `native/mma.cuh`
- `native/network.hpp`
- `native/projections.cuh`
- `native/router.hpp`
- `native/step_lora.hpp`
- `native/storage.hpp`
- `native/transfers.hpp`
- `native/workspace.hpp`
- `probe.sh`
- `runner.py`
- `tests/check_comfy.py`
- `tests/check_e8p_cuda.py`
- `tests/check_grouped.py`
- `tests/check_mini.py`
- `tests/check_nodes.py`
- `tests/check_probe.py`
- `tests/check_q1_cuda.py`
- `tests/editor_pairs.json`
- `tests/mini.cpp`
- `tests/native_reference.py`
- `tests/test_denoiser.py`

</details>

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
