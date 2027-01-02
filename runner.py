"""Small process adapter. The denoising executable has no Python interpreter."""
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
GIB = 1 << 30
STEP_LORA_FORMAT = "atomic-magi2-38e-velocity-v1"
# Existing adapters keep their original base_model metadata after a Hub rename.
MINI_BASE_MODELS = ("AtomicChat/MAGI-2-Mini", "AtomicChat/MAGI-2-W3A8-38E")


def _mini_layout(path, index, config):
    """Validate metadata without allocating or reading a bank of expert weights."""
    from safetensors import safe_open
    route = path / "route.safetensors"
    if not route.is_file() or not 0 < route.stat().st_size <= 2 * 1024**2:
        raise ValueError(f"Mini requires a valid {route}")
    if hashlib.sha256(route.read_bytes()).hexdigest() != config.get("atomic_packed_route_sha256"):
        raise ValueError("Mini route.safetensors does not match config.json. Use the same checkpoint revision.")
    fields = {}
    for bank, rows, width in (("W_gate_up", 4096, 512), ("W_down", 512, 2048)):
        prefix = f"block.layers.2.mlp.moe_mlp.{bank}."
        shapes = {"weight": (608, rows, width * 3 // 8), "weight_s_rel": (608, rows, width // 16),
                  "weight_s_channel": (608, rows), "weight_codebook": (8,)}
        for field, expected in shapes.items():
            name = prefix + field
            shard = index.get(name, "")
            if not shard or Path(shard).name != shard or not shard.endswith(".safetensors"):
                raise ValueError(f"Missing or invalid Mini shard for {name}")
            fields.setdefault(shard, {})[name] = expected
    for shard, tensors in fields.items():
        with safe_open(str(path / shard), framework="pt", device="cpu") as f:
            for name, expected in tensors.items():
                if tuple(f.get_slice(name).get_shape()) != expected:
                    raise ValueError(f"Expected Mini W3A8-38E {name} with shape {expected}")
    return 3, 38


def checkpoint_layout(path):
    """Read (weight bits, physical experts per head), independent of the folder name."""
    from safetensors import safe_open
    path = Path(path)
    key = "block.layers.2.mlp.moe_mlp.W_gate_up."
    if path.is_dir():
        idx = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        cfg = path / "config.json"
        config = json.loads(cfg.read_text()) if cfg.is_file() else {}
        physical = config.get("atomic_packed_experts", 256)
        if physical == 38:
            return _mini_layout(path, idx, config)
        if physical != 256:
            raise ValueError(f"Unsupported physical expert count: {physical}")
        shard = idx[key + "weight_s_channel"]
        if Path(shard).name != shard:
            raise ValueError("Invalid shard path")
        path = path / shard
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        shape = lambda name: tuple(f.get_slice(key + name).get_shape())
        if key + "weight_idx" in keys:
            valid = (shape("weight_codebook_e8p") == (256, 8)
                     and shape("weight_signs") == shape("weight_idx") == (4096, 4096, 64)
                     and shape("weight_s_rel") == (4096, 4096, 8))
            if valid:
                return 2, 256
        elif key + "weight_codebook" in keys:
            bits = {2: 1, 8: 3, 16: 4}.get(shape("weight_codebook")[0])
            if bits and shape("weight") == (4096, 4096, 64 * bits) and shape("weight_s_rel") == (4096, 4096, 32):
                return bits, 256
            if bits == 3 and shape("weight")[0] == 608:
                raise ValueError("Mini requires its directory with config.json, route.safetensors and the shard index")
    raise ValueError("Expected Atomic MAGI-2 W1A8, E8P, W3A8, W3A8-38E or W4A8 expert banks")


def checkpoint_bits(path):
    return checkpoint_layout(path)[0]


def is_step_lora(path, physical, steps):
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        md = f.metadata() or {}
    if md.get("format") != STEP_LORA_FORMAT:
        return False
    if physical != 38 or md.get("base_model") not in MINI_BASE_MODELS:
        raise ValueError("Atomic step LoRA requires the matching Mini W3A8-38E checkpoint")
    if steps not in (6, 8) or md.get("steps") != str(steps):
        raise ValueError(f"This Mini step LoRA requires {md.get('steps')} sampler steps")
    return True


def cache_plan(ram, vram, free_ram, free_vram, tokens, compact=False, mini=False):
    # Reserve room for ComfyUI, allocator fragmentation, VAEs, pinned buffers
    # and residuals. A request can lower either limit. Zero disables a cache.
    spare = 12 + (4 if compact else 7) * max(1.0, tokens / 61000.)
    if mini and compact and tokens <= 16384:
        # A 640x352 Mini clip used ~7.5 GiB outside its expert cache.
        spare = 11
    safe_vram = max(0, math.floor(free_vram / GIB - spare))
    safe_ram = max(0, math.floor(free_ram / GIB) - 30) if free_ram is not None else 0
    return (min(ram, safe_ram) if ram >= 0 else min(208, safe_ram),
            min(vram, safe_vram) if vram >= 0 else min(24, safe_vram))


def native_env(device_index, torch_lib, gemm, pinned_cache_gib=0):
    """Respect ComfyUI's visible device list, including UUID and MIG mappings."""
    env = os.environ.copy()
    # A previous invocation must never condition a new text-only job.
    env.pop("ATOMIC_I2V_LATENT", None)
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[device_index].strip()
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(device_index)
    paths = [ROOT / "build", torch_lib, *sorted((torch_lib.parent.parent / "nvidia").glob("*/lib"))]
    env["LD_LIBRARY_PATH"] = os.pathsep.join([str(p) for p in paths if p.is_dir()]
                                            + [s for s in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if s])
    env.setdefault("OMP_NUM_THREADS", str(min(12, os.cpu_count() or 1)))
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    fast = gemm in ("mma_fast", "mma_i8", "mma_fused")
    env["ATOMIC_GEMM"] = "mma" if fast else gemm
    env["ATOMIC_RMS"] = "1" if fast else "0"
    env["ATOMIC_PIN_GIB"] = str(pinned_cache_gib)
    # An inherited experimental flag must not silently change a selected preset.
    for name in ("ATOMIC_STRIPE", "ATOMIC_INT8_EXPERTS", "ATOMIC_ROPE", "ATOMIC_NORM", "ATOMIC_H256", "ATOMIC_PROJ"):
        env.pop(name, None)
        if gemm == "mma_i8" or (gemm == "mma_fused" and name != "ATOMIC_INT8_EXPERTS"):
            env[name] = "1"
    return env


def run_events(command, env, progress, interrupt, terminal="done"):
    """Read JSON events, preserving cancellation even while the GPU has no output."""
    with tempfile.TemporaryFile() as err, selectors.DefaultSelector() as selector:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL,
                                env=env, bufsize=0)
        selector.register(proc.stdout, selectors.EVENT_READ)
        events = []
        try:
            pending = b""
            while True:
                interrupt()
                if not selector.select(timeout=0.25):
                    continue
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                pending += chunk
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    if not line:
                        continue
                    event = json.loads(line)
                    events.append(event)
                    if event["event"] == "step":
                        progress(event["step"])
                    if event["event"] != "initial_noise":
                        print("[Atomic MAGI-2]", line.decode("utf8"), flush=True)
            if proc.wait() or not events or events[-1]["event"] != terminal or pending:
                err.seek(0)
                raise RuntimeError("magi-denoise failed: " + err.read().decode("utf8", "replace")[-3500:])
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            proc.stdout.close()
        return events


def sample_native(bundle, cond, args, device, gemm, progress, interrupt, probe_steps=0):
    import torch
    from safetensors.torch import load_file, save_file
    exe = ROOT / "build" / "magi-denoise"
    if not exe.is_file():
        raise FileNotFoundError(f"Missing {exe}. Build the native engine using build.sh.")
    mini = bundle.get("physical") == 38
    if mini and gemm != "mma_i8":
        raise ValueError("Mini requires Native / INT8 MoE (Q3, Q4)")
    env = native_env(device.index if device.index is not None else torch.cuda.current_device(),
                     Path(torch.__file__).resolve().parent / "lib", gemm, bundle.get("pinned_cache_gib", 0))
    with tempfile.TemporaryDirectory(prefix="atomic-magi-") as tmp:
        src, dst = Path(tmp) / "inputs.safetensors", Path(tmp) / "latents.safetensors"
        texts = cond.get("texts") or [cond["text"]]
        save_file({str(i): t.detach().contiguous().cpu().clone() for i, t in enumerate(texts)}, str(src))
        first = bundle.get("first_frame")
        if first is not None:
            expected = (48, 1, args["height"] // 16, args["width"] // 16)
            if len(texts) != 1 or tuple(first.shape) != expected or not torch.isfinite(first).all():
                raise ValueError(f"Expected a single prompt and a finite first-frame latent of shape {expected}")
            anchor = Path(tmp) / "first.safetensors"
            save_file({"latent": first}, str(anchor))
            env["ATOMIC_I2V_LATENT"] = str(anchor)
        swap = bundle["swap"]
        cmd = [str(exe), str(bundle["model_path"]), str(src), str(dst),
               *(str(args[k]) for k in ("width", "height", "fps", "seconds", "steps", "seed")),
               str(swap.vram_cache_gb), str(swap.ram_cache_gb)]
        for adapter in bundle.get("loras", []):
            if adapter.get("step_lora"):
                cmd.append("--step-lora")
            cmd.extend([str(adapter["path"]), str(adapter["strength"])])
        if mini:
            cmd.append("--mini-38e")
        if probe_steps:
            if probe_steps not in (1, 2) or probe_steps > args["steps"]:
                raise ValueError("A probe supports one or two steps within the schedule")
            cmd.extend(["--probe-steps", str(probe_steps)])
        try:
            events = run_events(cmd, env, progress, interrupt, "probe_done" if probe_steps else "done")
        except RuntimeError as err:
            if mini and "magi-denoise MODEL_FILE_OR_DIR" in str(err) and "--mini-38e" not in str(err):
                raise RuntimeError("The installed magi-denoise predates Mini. Rebuild the node using build.sh.") from err
            raise
        if mini and not any(e["event"] == "start" and e.get("physical") == 38 for e in events):
            raise RuntimeError("The native sampler did not confirm a 38-expert bank. Rebuild using build.sh.")
        count = probe_steps or args["steps"]
        if [e["step"] for e in events if e["event"] == "step"] != list(range(1, count + 1)):
            raise RuntimeError("Incomplete trajectory")
        latents = load_file(str(dst))
        expected_keys = {f"{m}_lats{i}" for m in ("video", "audio") for i in range(len(texts))}
        if latents.keys() != expected_keys or not all(torch.isfinite(t).all() for t in latents.values()):
            raise RuntimeError("Invalid native latents")
        if first is not None:
            if not any(e.get("event") == "first_frame" for e in events):
                raise RuntimeError("This magi-denoise build lacks image guidance. Update the binaries or run build.sh.")
            if not torch.equal(latents["video_lats0"][:, :1], first):
                raise RuntimeError("The native sampler failed to preserve the first video latent.")
        batch = {k: [latents[k + str(i)].clone() for i in range(len(texts))]
                 for k in ("video_lats", "audio_lats")}
        batch.update(video_lat=batch["video_lats"][0], audio_lat=batch["audio_lats"][0],
                     model_path=bundle["model_path"], code_dir=bundle["code_dir"], batch_size=len(texts),
                     width=args["width"], height=args["height"], fps=args["fps"], recommended_tile_size=0)
        return batch, events


def encode_standalone(encoder, prompts, device, interrupt):
    """Call W4A8 in a fresh process. Do not mutate ComfyUI's backend preferences."""
    import sys
    import torch
    from safetensors.torch import load_file
    from .backend import paths

    if device.type != 'cuda' or not encoder.is_file() or encoder.suffix.lower() != '.safetensors':
        raise ValueError('Standalone encoding expects Qwen W4A8 on CUDA')
    tokenizer = paths.find_tokenizer_dir(encoder, paths.find_magi2_code_dir())
    env = native_env(device.index if device.index is not None else torch.cuda.current_device(),
                     Path(torch.__file__).resolve().parent / 'lib', 'mma')
    with tempfile.TemporaryDirectory(prefix='atomic-qwen-') as tmp:
        spec, output = Path(tmp)/'request.json', Path(tmp)/'embeddings.safetensors'
        spec.write_text(json.dumps(dict(encoder=str(encoder), tokenizer=str(tokenizer), prompts=prompts)))
        run_events([sys.executable, str(ROOT/'encoder_worker.py'), str(spec), str(output)],
                   env, lambda n: None, interrupt)
        items = load_file(str(output))
        texts = [items[str(i)] for i in range(len(prompts))]
        if not all(t.ndim == 2 and t.shape[1] == 5120 and torch.isfinite(t).all() for t in texts):
            raise ValueError('Invalid Qwen features')
    return dict(text=texts[0], texts=texts, prompt=prompts[0], prompts=prompts)
