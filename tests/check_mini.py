"""Offline loader and node tests. Use sparse tensor files and intercept only the GPU process."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('atomic', ROOT/'__init__.py', submodule_search_locations=[str(ROOT)])
atomic = importlib.util.module_from_spec(spec)
sys.modules['atomic'] = atomic
spec.loader.exec_module(atomic)
from atomic import nodes, runner
from atomic import backend


def rejects(fn, message):
    try:
        fn()
    except ValueError as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError(f'Expected an error containing {message!r}')


def sparse_shard(folder, bits, physical):
    """Use actual safetensors headers without storing any weight payload."""
    header, offset = {}, 0
    for bank, rows, width in [('W_gate_up', 4096, 512), ('W_down', 512, 2048)]:
        n = physical * 16
        fields = {'weight_s_channel': ('F32', [n, rows])}
        if bits == 2:
            fields.update(weight_idx=('U8', [n, rows, width//8]), weight_signs=('U8', [n, rows, width//8]),
                          weight_codebook_e8p=('F32', [256, 8]), weight_s_rel=('F8_E4M3', [n, rows, width//64]))
        else:
            fields.update(weight=('I8', [n, rows, width*bits//8]), weight_codebook=('F32', [1 << bits]),
                          weight_s_rel=('F8_E4M3', [n, rows, width//16]))
        for field, (dtype, shape) in fields.items():
            size = math.prod(shape) * (4 if dtype == 'F32' else 1)
            key = f'block.layers.2.mlp.moe_mlp.{bank}.{field}'
            header[key] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + size])
            offset += size
    desc = json.dumps(header).encode()
    desc += b' ' * (-len(desc) % 8)
    file = folder/'test.safetensors'
    with file.open('wb') as f:
        f.write(struct.pack('<Q', len(desc)))
        f.write(desc)
        f.truncate(8 + len(desc) + offset)
    (folder/'model.safetensors.index.json').write_text(json.dumps({'weight_map': dict.fromkeys(header, file.name)}))
    return file


def routing(folder, duplicate=False):
    keep = torch.zeros((36, 16, 1, 256), dtype=torch.uint8)
    slots = torch.zeros_like(keep)
    live = (torch.arange(38)*53+91) % 256
    keep[..., live] = 1
    slots[..., live] = torch.arange(38, dtype=torch.uint8)
    if duplicate:
        slots[4, 8, 0, live[1]] = 0
    path = folder/'route.safetensors'
    save_file(dict(keep=keep, map=slots, bias=(keep.float()-1)*1e6), str(path))
    cfg = dict(atomic_packed_experts=38, atomic_packed_route_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               num_layers=40, hidden_size=6144, mhc_config={'num_stream': 4},
               moe_config=dict(num_heads=16, num_experts=256, top_k=8, route_scale=5.16,
                               expert_intermediate_size=2048, split_merge_intermediate_size=8192,
                               moe_layers=list(range(2, 38))))
    (folder/'config.json').write_text(json.dumps(cfg))
    return path


def exercise_node(folder):
    lora = folder/'six.safetensors'
    def adapter_for(base):
        save_file({'stub': torch.ones(1)}, str(lora), metadata={
            'format': runner.STEP_LORA_FORMAT, 'steps': '6', 'base_model': base})

    adapter_for('AtomicChat/MAGI-2-W3A8')
    rejects(lambda: runner.is_step_lora(lora, 38, 6), 'Mini')
    adapter_for('AtomicChat/MAGI-2-W3A8-38E')
    assert runner.is_step_lora(lora, 38, 6)
    adapter_for('AtomicChat/MAGI-2-Mini')
    rejects(lambda: runner.is_step_lora(lora, 256, 6), 'Mini')
    rejects(lambda: runner.is_step_lora(lora, 38, 8), '6 sampler steps')
    assert runner.is_step_lora(lora, 38, 6)
    assert not runner.is_step_lora(folder/'route.safetensors', 38, 6)

    def simulate(cmd, env, progress, interrupt, terminal):
        assert cmd[1] == str(folder) and env['ATOMIC_INT8_EXPERTS'] == '1' and env['ATOMIC_GEMM'] == 'mma'
        mini = '--mini-38e' in cmd
        tail = ['--mini-38e'] if mini else []
        if cmd[8] == '6':
            tail = ['--step-lora', str(lora), '1.0'] + tail
        count = int(cmd[8])
        if terminal == 'probe_done':
            tail.extend(['--probe-steps', '2'])
            count = 2
        assert cmd[12:] == tail, cmd
        events = []
        video = torch.ones(48, 2, 22, 40)
        if 'ATOMIC_I2V_LATENT' in env:
            path = Path(env['ATOMIC_I2V_LATENT'])
            assert path.parent == Path(cmd[2]).parent
            frame = load_file(str(path))['latent']
            assert torch.equal(frame, latent)
            video[:, :1] = frame
            events.append(dict(event='first_frame',tokens=880))
        save_file({'video_lats0': video, 'audio_lats0': torch.ones(2)}, cmd[3])
        return (events + [dict(event='start', physical=38 if mini else 256)] +
                [dict(event='step', step=j+1) for j in range(count)] + [dict(event=terminal)])

    (folder/'build').mkdir()
    (folder/'build/magi-denoise').touch()
    latent = torch.randn(48, 1, 22, 40)
    pipeline = SimpleNamespace(SwapConfig=SimpleNamespace, get_device=lambda: torch.device('cuda:0'),
                               encode_first_frame=lambda *args: latent.clone(),
                               free_memory=lambda d: None, check_interrupted=lambda: None)
    ops = SimpleNamespace(_mem_available_bytes=lambda: 64*runner.GIB)
    comfy = SimpleNamespace(ProgressBar=lambda n: None)
    with patch.object(runner, 'ROOT', folder), patch.object(runner, 'run_events', simulate), \
         patch.object(nodes, 'asset', lambda kind, name: folder if kind == 'model' else lora), \
         patch.object(torch.cuda, 'mem_get_info', lambda d: (31*runner.GIB, 32*runner.GIB)), \
         patch.dict(sys.modules, {'comfy.utils': comfy}), \
         patch.multiple(backend, create=True, pipeline=pipeline, trace=None, w4a8_ops=ops):
        sampler = nodes.AtomicMagi2Sampler()
        args = json.loads((ROOT/'examples/Mini_38E_8step.json').read_text())['2']['inputs']
        args['conditioning'] = {'text': torch.zeros(16, 5120)}
        for engine in ('Triton', 'Native / MMA', 'Native / cuBLAS'):
            rejects(lambda: sampler.sample(**{**args, 'engine': engine}), 'INT8 MoE')
        with patch.dict(os.environ, {'ATOMIC_I2V_LATENT': 'stale'}):
            data, log = sampler.sample(**args)
            assert not json.loads(log)['image_guided']
        assert data['batch_size'] == 1 and json.loads(log)['physical_experts_per_head'] == 38
        assert json.loads(log)['bits'] == 3 and not json.loads(log)['step_lora']
        image = torch.zeros(1, 352, 640, 3)
        guided = dict(args, first_frame=image)
        for bad in [image.expand(2, -1, -1, -1), image[..., :1]]:
            rejects(lambda: sampler.sample(**dict(args, first_frame=bad)), 'one RGB')
        rejects(lambda: sampler.sample(**dict(guided, conditioning={'texts':[args['conditioning']['text']] * 2})), 'single prompt')
        for physical in (38, 256):
            with patch.object(nodes, 'checkpoint_layout', return_value=(3, physical)):
                data, report = sampler.sample(**guided)
                assert torch.equal(data['video_lat'][:, :1], latent)
                assert json.loads(report)['image_guided']
        with patch.object(nodes, 'checkpoint_layout', return_value=(4, 256)):
            rejects(lambda: sampler.sample(**guided), 'Image-to-video')
        with patch.object(pipeline, 'encode_first_frame', return_value=torch.zeros(48,1,16,16)):
            rejects(lambda: sampler.sample(**guided), 'first-frame latent')
        def stale_build(*args):
            return [e for e in simulate(*args) if e['event'] != 'first_frame']
        with patch.object(runner, 'run_events', stale_build):
            try:
                sampler.sample(**guided)
            except RuntimeError as err:
                assert 'lacks image guidance' in str(err)
            else:
                raise AssertionError('The node silently ignored the input image')
        args.update(steps=6, lora=lora.name)
        report = nodes.AtomicMagi2Probe().measure(2, **args)['result'][0]
        assert json.loads(report)['step_lora'] and json.loads(report)['probe_steps'] == 2


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for bits in (1, 2, 3, 4):
            single = sparse_shard(folder, bits, 256)
            source = single if bits == 2 else folder
            assert runner.checkpoint_layout(source) == (bits, 256)
            assert runner.checkpoint_bits(source) == bits
        sparse_shard(folder, 3, 38)
        rejects(lambda: runner.checkpoint_layout(folder), 'config.json')
        path = routing(folder)
        assert runner.checkpoint_layout(folder) == (3, 38)
        exercise_node(folder)
        if len(sys.argv) > 1:
            subprocess.run([sys.argv[1], folder], check=True)
            routing(folder, duplicate=True)
            proc = subprocess.run([sys.argv[1], folder], capture_output=True, text=True)
            assert proc.returncode and 'Duplicate Mini physical expert ID' in proc.stderr, proc.stderr
            routing(folder)
        with path.open('ab') as f:
            f.write(b'x')
        rejects(lambda: runner.checkpoint_layout(folder), 'does not match')
        routing(folder)
        sparse_shard(folder, 4, 38)
        rejects(lambda: runner.checkpoint_layout(folder), 'Expected Mini')
    print('Q1, E8P, Q3, Q4, Mini, incompatible settings, sampler and probe arguments passed')


if __name__ == '__main__':
    main()
