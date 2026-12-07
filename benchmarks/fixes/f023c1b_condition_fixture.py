"""Extract exact BF16 conditioner tensors and capture for a Basalt/cuBLAS differential."""
import argparse,json,struct
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
for name in ('pack','trace','basalt_trace','output'):p.add_argument(name,type=Path)
a=p.parse_args()
if not a.output.is_dir():p.error('output must exist')
s=a.trace.read_text(); d=json.JSONDecoder().raw_decode(s.split('F023C_ORACLE_JSON=',1)[1])[0]
features=d['features']; assert len(features)==10240
(a.output/'fc_input.bf16').write_bytes(struct.pack('<10240H',*features))
with a.pack.open('rb') as f:
 h=f.read(64);assert h[:8]==b'BASALTMF'; version,count=struct.unpack_from('<II',h,8);assert version==2
 sections=[f.read(128) for _ in range(count)];entries=[x for x in sections if x[:64].split(b'\0',1)[0]==b'dflash2'];assert len(entries)==1
 offset,length=struct.unpack_from('<QQ',entries[0],64);f.seek(offset);sz=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(sz));start=offset+8+sz
 for name,out,shape in (('fc.weight','fc_weight.bf16',[2048,10240]),('hidden_norm.weight','fc_norm.bf16',[2048])):
  x=header[name];assert x['dtype']=='BF16' and x['shape']==shape;lo,hi=x['data_offsets'];assert hi-lo==2*__import__('math').prod(shape);f.seek(start+lo);data=f.read(hi-lo);assert len(data)==hi-lo;(a.output/out).write_bytes(data)
for name in ('commit_fc.f32','commit_norm.bf16'):(a.output/name).write_bytes((a.basalt_trace/name).read_bytes())
