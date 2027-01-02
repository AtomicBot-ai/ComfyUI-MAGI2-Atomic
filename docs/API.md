# Nodes and API

[Install](INSTALL.md) · [Workflows](../examples/README.md) · [Mini](MINI.md) · [Hardware](HARDWARE.md)

## Graph

| Node | Input | Output |
|---|---|---|
| `AtomicMagi2Encode` | English prompt text and a Qwen encoder | Text conditioning for one or more clips |
| `AtomicMagi2Sampler` | Conditioning, model, engine, dimensions, schedule, optional first image | Video and audio latents, plus `report_json` |
| `AtomicMagi2Probe` | Native sampler settings and `probe_steps` | Timing report after one or two steps |
| `AtomicMagi2Decode` | Latents and two decoders | Images, audio and fps for the built-in `CreateVideo` and `SaveVideo` nodes |

Text-only batches use a line containing only `---` between prompts. The first clip uses `seed` and each subsequent clip increments it by one. The standalone W4A8 option runs Qwen in a separate process. The [four-clip graph](../examples/Q3_16step_INT8_MoE.json) requests a 144 GiB host cache. Start with a single clip before batching. Image guidance accepts one prompt and one image per job.

## Queue a graph

Start ComfyUI locally. From its root, choose the [12 GB public Q3 graph](../benchmarks/rtx-5070-q3/workflow.json) or replace the graph path with a file in the [API column](../examples/README.md). Editor templates contain canvas geometry and are unsuitable for the prompt endpoint.

```bash
NODE=custom_nodes/ComfyUI-MAGI2-Atomic
GRAPH="$NODE/benchmarks/rtx-5070-q3/workflow.json"
python - "$GRAPH" <<'PY'
import json, sys, time, urllib.request, urllib.error
from pathlib import Path
base = "http://127.0.0.1:8188/api/"
graph = json.loads(Path(sys.argv[1]).read_text())
if "nodes" in graph:
    raise SystemExit("Select the API JSON from the examples table.")
try:
    request = urllib.request.Request(base + "prompt", json.dumps({"prompt": graph}).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        ack = json.load(reply)
except urllib.error.HTTPError as error:
    raise SystemExit(error.read().decode())
job = ack["prompt_id"]
print("Queued", job, flush=True)
while True:
    with urllib.request.urlopen(base+"history/"+job, timeout=30) as reply:
        item = json.load(reply).get(job)
    if item:
        if item["status"]["status_str"] != "success":
            raise SystemExit(item["status"]["messages"])
        print(json.dumps(item["outputs"], indent=2))
        break
    time.sleep(2)
PY
```

The result lists output filenames and subfolders. For image-guided jobs, put the input picture on the **ComfyUI server** in its input directory and set node `6`, field `inputs.image`, to the filename. A path on the client is insufficient for a remote server.

## Probe

Set `GRAPH="$NODE/examples/Mini_38E_probe.json"` for two steps of the eight-step Mini schedule. For a full Q3 batch select [Q3_probe_INT8_MoE.json](../examples/Q3_probe_INT8_MoE.json). The probe runs the beginning of the configured schedule and stops before decoding. It does not create an MP4. Compare the same step number and cache state across builds.

## Parameters and limits

- `width` and `height` use multiples of 16. The UI accepts 64–2048 pixels. The two fps choices are 12.5 and 25. The sampler aligns duration with the temporal VAE stride. Five seconds at 12.5 fps produces 65 frames.
- Native routing accepts up to 125,000 tokens across the whole batch. INT8 MoE requires at least 4,096. Resolution, frame count and text length all matter.
- Mini requires **Native / INT8 MoE (Q3, Q4)**. Full Q3 and Q4 also support that engine. The E8P workflow selects a different path. See the [engine presets](../examples/README.md).
- `first_frame` is optional. [Image guidance](I2V.md) requires a single RGB image and one W3A8 prompt. The text-only path leaves this port disconnected.
- `ram_cache_gib`, `vram_cache_gib` and `pinned_cache_gib` set expert-cache ceilings. See [hardware](HARDWARE.md). `tile_size` belongs to the video decoder. Zero selects its default.
- `lora` and `strength` select an optional projection adapter. Six- and eight-step Mini adapters must match their schedule. [Details](MINI.md#schedules-and-optional-adapters).

## Read the report

`physical_experts_per_head` is 38 for Mini and 256 for the full bank. `step_lora` identifies a schedule-specific adapter. `image_guided` indicates a connected first frame. `elapsed_s` measures the sampler node. For the native process, inspect the final `done.total_s`, and use ComfyUI history timestamps for the entire graph. Node, process and end-to-end times include different work.

[Recorded Mini events](../benchmarks/rtx-5090-mini/i2v.json) show the first-frame token count, initial layer submissions, step durations, memory and read traffic. The event stream can be viewed in the server console. The standard video workflow leaves the sampler's second output unconnected.

## Inside the sampler

[The native executable](../native/denoise.cpp) runs as a separate process. It passes compressed expert banks to the [CUDA kernels](../native/experts.cu). [Grouped token routing](../native/batched.cuh) combines work for the same expert across text-only clips. Each clip retains its own attention sequence. [Tiled matrix multiplication](../native/mma.cuh) uses Tensor Cores. [Weight transfers](../native/transfers.hpp) overlap staging and compute. Mini's [router](../native/router.hpp) maps the 256 original expert IDs to the 38 stored slots in each head.

The Python adapter validates checkpoint shapes, runs ComfyUI integration, handles cancellation and checks the output tensors. A native sampler still uses ComfyUI for the graph and Python for encoding and decoding.
