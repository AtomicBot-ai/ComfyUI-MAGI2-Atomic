"""Offline schema, batch, event delivery and cancellation checks. No GPU required."""
import importlib.util
import os
from pathlib import Path
import tempfile
import json
import sys
import time

root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('atomic',root/'__init__.py',submodule_search_locations=[str(root)])
atomic=importlib.util.module_from_spec(spec)
sys.modules['atomic']=atomic
spec.loader.exec_module(atomic)
from atomic import runner
registry=atomic.NODE_CLASS_MAPPINGS
assert set(registry)==set(atomic.NODE_DISPLAY_NAME_MAPPINGS)
seen=set()
pairs=json.loads((root/'tests/editor_pairs.json').read_text())
examples=set((root/'examples').rglob('*.json'))
for file in sorted(examples | {root/p for p in pairs.values()}):
    graph=json.loads(file.read_text())
    for i,node in graph.items():
        name=node['class_type']
        if name=='LoadImage':
            assert (root/'examples/inputs'/node['inputs']['image']).is_file()
            continue
        if name in ('CreateVideo','SaveVideo'):continue
        cls=registry[name]
        schema=cls.INPUT_TYPES()
        inputs={**schema['required'],**schema.get('optional',{})}
        assert set(schema['required'])<=set(node['inputs'])<=set(inputs)
        for key,value in node['inputs'].items():
            kind=inputs[key][0]
            if isinstance(value,list):
                source=graph[value[0]]['class_type']
                outputs=('IMAGE','MASK') if source=='LoadImage' else registry[source].RETURN_TYPES
                assert outputs[value[1]]==kind
            elif isinstance(kind,list):
                assert value in kind,(key,value)
    mini=graph['2']['inputs']['model']=='magi2_w3a8_38e'
    if mini:
        sampler=graph['2']['inputs']
        assert sampler['model']=='magi2_w3a8_38e' and sampler['engine']=='Native / INT8 MoE (Q3, Q4)'
        assert sampler['steps'] in (8,10,16) and sampler['lora']=='Off'
    if graph['2']['class_type']=='AtomicMagi2Probe':
        assert len(graph)==2 and graph['2']['inputs']['probe_steps']==2
        assert graph['2']['inputs']['steps']==(8 if mini else 16)
        seen.add(file)
        continue
    assert graph['4']['inputs']==dict(images=['3',0],audio=['3',1],fps=['3',2])
    one=mini or 'first_frame' in graph['2']['inputs'] or file not in examples
    assert len(graph['1']['inputs']['prompts'].split('---'))==(1 if one else 4)
    seen.add(file)
assert {'Mini_38E_8step.json','Mini_38E_probe.json','mini-skater-16.json','q3-skater.json'} <= {p.name for p in seen}

# The drag-and-drop graph must point to the same ports and presets as the API graph.
def check_pair(stem, path):
    ui=json.loads((root/'example_workflows'/(stem+'.json')).read_text())
    api=json.loads((root/path).read_text())
    nodes={n['id']:n for n in ui['nodes']}
    assert {str(i):n['type'] for i,n in nodes.items()}=={i:n['class_type'] for i,n in api.items()}
    for idx,src,out,dst,slot,kind in ui['links']:
        parent,child=nodes[src]['outputs'][out],nodes[dst]['inputs'][slot]
        assert idx in parent['links'] and child['link']==idx and parent['type']==child['type']==kind
        assert api[str(dst)]['inputs'][child['name']]==[str(src),out]
    for i in (1,2,3):
        schema=registry[nodes[i]['type']].INPUT_TYPES()
        values=[]
        for k in {**schema['required'],**schema.get('optional',{})}:
            if k not in api[str(i)]['inputs']:
                assert k=='first_frame'
                continue
            value=api[str(i)]['inputs'][k]
            if not isinstance(value,list):
                values.append(value)
                if k=='seed':values.append('fixed')
        assert nodes[i]['widgets_values']==values,stem
    assert nodes[5]['widgets_values']==[api['5']['inputs'][k] for k in ('filename_prefix','format','codec')]
    if '6' in api:
        assert nodes[6]['widgets_values'][0]==api['6']['inputs']['image']
        assert api['2']['inputs']['first_frame']==['6',0]
assert {f.stem for f in (root/'example_workflows').glob('*.json')}==pairs.keys()
for stem,path in pairs.items():
    check_pair(stem,path)
os.environ['ATOMIC_INT8_EXPERTS']='1'
env=runner.native_env(0,root,'mma_fast')
assert 'ATOMIC_INT8_EXPERTS' not in env and env['ATOMIC_RMS']=='1'
env=runner.native_env(0,root,'mma_i8',24)
assert env['ATOMIC_GEMM']=='mma' and env['ATOMIC_INT8_EXPERTS']=='1' and env['ATOMIC_PIN_GIB']=='24'
for key in ('ATOMIC_STRIPE','ATOMIC_ROPE','ATOMIC_NORM','ATOMIC_H256','ATOMIC_RMS','ATOMIC_PROJ'):
    assert env[key]=='1'
env=runner.native_env(0,root,'mma_fused')
assert env['ATOMIC_GEMM']=='mma' and env['ATOMIC_STRIPE']=='1' and 'ATOMIC_INT8_EXPERTS' not in env
del os.environ['ATOMIC_INT8_EXPERTS']
assert runner.cache_plan(144,12,175*runner.GIB,31*runner.GIB,60980)==(144,12)
assert runner.cache_plan(144,12,28*runner.GIB,21*runner.GIB,60980)==(0,2)
assert runner.cache_plan(0,0,100*runner.GIB,31*runner.GIB,60980)==(0,0)
assert runner.cache_plan(24,20,64*runner.GIB,31*runner.GIB,15239,True,True)==(24,20)
assert runner.cache_plan(24,20,24*runner.GIB,10*runner.GIB,15239,True,True)==(0,0)
progress=[]
events = json.dumps(dict(event="step", step=1)) + chr(10) + json.dumps(dict(event="done"))
runner.run_events([sys.executable,'-c','print('+repr(events)+')'],
                  os.environ.copy(),progress.append,lambda:None)
assert progress==[1]
def stop():raise InterruptedError
start=time.monotonic()
try:
    runner.run_events([sys.executable,'-c','import time;time.sleep(12)'],os.environ.copy(),progress.append,stop)
except InterruptedError:pass
else:raise AssertionError
assert time.monotonic()-start < 5
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    print("checkpoint",runner.checkpoint_bits(path))
    assert runner.checkpoint_bits(path)==3
print(len(seen),'workflows, 4 nodes, cache planning, progress delivery, cancellation OK')
