"""Compare archived, forced-history block-zero residuals without rerunning GPUs."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import struct

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('cpu', type=Path)
p.add_argument('gpu', type=Path)
p.add_argument('capy', type=Path)
p.add_argument('out', type=Path)
a = p.parse_args()
spec = importlib.util.spec_from_file_location('npy_reader', Path(__file__).with_name('f010_compare_logits.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
cpu, gpu = json.loads(a.cpu.read_text()), json.loads(a.gpu.read_text())
if cpu['token_ids'] != gpu['token_ids'] or gpu['position'] != len(cpu['token_ids'])-1:
    raise SystemExit('input histories or positions differ')
# The archived CPU JSON has decimal float text; restore its original FP32 values.
x = [struct.unpack('<f', struct.pack('<f', v))[0] for v in cpu['tokens'][-1]['block_output']]
y = [struct.unpack('<f', struct.pack('<I', word))[0] for word in gpu['layers'][0]['residual_f32_bits']]
z, meta = m.npy(a.capy)
if not (len(x)==len(y)==len(z)==8192 and meta['shape']==(8192,)):
    raise SystemExit('unexpected residual shape')
def compare(v, w):
    ds = [float(q)-float(r) for q,r in zip(v,w)]
    return {'relative_l2': math.sqrt(sum(d*d for d in ds)/sum(float(r)*float(r) for r in w)),
            'max_absolute': max(map(abs,ds)), 'changed_count': sum(d != 0 for d in ds)}
result={'ids':gpu['token_ids'], 'position':gpu['position'], 'count':len(x),
        'cpu_vs_gpu':compare(x,y), 'cpu_vs_capy':compare(x,z), 'gpu_vs_capy':compare(y,z),
        'scope':'Archival captures; CPU M10, resident GPU F011, Capy prefill M11. No per-operator Capy capture; not proof of first divergent operation.'}
a.out.write_text(json.dumps(result,indent=2)+'\n')
