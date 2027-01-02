# Contributing to Atomic MAGI-2

Use [issues](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/issues) for reproducible failures. State the checkpoint format, physical experts per head, hardware, runtime and the first failing stage. Include only inputs you have permission to share. See [troubleshooting](docs/TROUBLESHOOTING.md).

## Check a change

Run from the node directory. The schema check and benchmark verification use the standard library. For integration checks use the Python environment of a working ComfyUI checkout.

```bash
python -B tests/check_nodes.py
python -B benchmarks/verify.py
python -B tests/check_mini.py
python -B tests/check_comfy.py /path/to/ComfyUI
```

The native reference tests can run on a CPU. Install the development headers for nlohmann-json and OpenSSL, CMake 3.24+, a C++20 compiler and PyTorch. The fixture is small and contains no production weights.

```bash
cmake -S native -B build/cpu -DATOMIC_CUDA=OFF \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build/cpu --target magi-denoise magi-mini-check --parallel 2
python -B tests/check_mini.py build/cpu/magi-mini-check
python -B tests/test_denoiser.py build/cpu/magi-denoise
```

The tests cover malformed routes, 38- and 256-expert layouts, workspace bounds, stale binaries, time schedules, cancellation, image validation and numeric agreement with a small reference. When adding an editor template, include its API counterpart and update [the pairing manifest](tests/editor_pairs.json).

## Report performance

Record the build, machine, RAM cap, GPU architecture, disk throughput, exact revision of each model, seed, actual frame count, adapter and cache state. Keep warm and cold measurements separate. If comparing engines, match embeddings and initial video and audio noise. Report the sampler and time through MP4 separately. Include a completed clip check before claiming end-to-end performance. Label synthetic tests and short probes.

Keep the [license](LICENSE), [notice](NOTICE) and [list of changes](CHANGES.md) with redistributed builds. Do not commit credentials, private checkpoints, user prompts or machine-specific logs.
