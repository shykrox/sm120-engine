"""Compare common Feyd89 Q6 outputs and Basalt selector on captured natural prefixes."""
import argparse,json,re,shutil,struct,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
for n in ('head_binary','basalt_binary','target','draft','task','captures','output'):p.add_argument(n,type=Path)
p.add_argument('--names',nargs='+',default=['code','conversation','reasoning','json'])
a=p.parse_args(); a.task=a.task.resolve(strict=True);a.output=a.output.resolve(strict=True)
base=Path(__file__).with_name('f023c1b-basalt.py');head=Path(__file__).with_name('f023c1b_head_run.py');results={}
for name in a.names:
 trace=(a.captures/f'{name}-native-capture.log').read_text();d=json.JSONDecoder().raw_decode(trace.split('F023C_ORACLE_JSON=',1)[1])[0];m=re.search(r'ids=([^,\s]+(?:,[^,\s]+){6})',trace)
 if not m:raise ValueError('missing SM120 proposals')
 actual=[int(x) for x in m.group(1).split(',')]; start=(4*8+7)*8*2048+2048; data=d['all_layer_stages'][start:start+7*2048]
 if len(data)!=7*2048:raise ValueError('bad SM120 final norms')
 norm=a.task/f'{name}-sm120-final.bf16';norm.write_bytes(struct.pack(f'<{len(data)}H',*data))
 out=a.task/f'{name}-head-results';manifest=a.task/f'{name}-head-run.json';bt=a.task/f'{name}-native-basalt'
 subprocess.run([sys.executable,'-B',str(head),str(a.head_binary),str(a.target),str(bt/'final_norm_packed.bf16'),str(norm),str(out),str(manifest)],stdout=subprocess.DEVNULL,check=True)
 fixture=a.task/f'{name}-native-head-fixture';shutil.copytree(a.task/f'{name}-native-fixture',fixture);shutil.copyfile(out/'basalt_logits.f32',fixture/'head_logits.f32')
 btrace=a.task/f'{name}-native-head-basalt';run=a.task/f'{name}-native-head-run.json'
 subprocess.run([sys.executable,'-B',str(base),'run',str(a.basalt_binary),str(a.draft),str(fixture),str(btrace),str(run),'--timeout','1200'],check=True)
 expected=list(struct.unpack('<7i',(btrace/'proposals.i32').read_bytes()));metrics=json.loads((out/'metrics.json').read_text());results[name]={'sm120_proposals':actual,'basalt_proposals':expected,'proposals_equal':actual==expected,'head':metrics};print(name,'equal',actual==expected,'relative_l2',metrics['metrics']['relative_l2'],flush=True)
(a.output/'natural-head-results.json').write_text(json.dumps(results,indent=2)+'\n')
