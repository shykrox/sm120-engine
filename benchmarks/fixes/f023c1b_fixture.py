"""Extract a bounded same-input GEMM witness from the archived F023C trace and RadixArk section."""
import argparse
import array
import json
from pathlib import Path
import struct
import sys
sys.path.insert(0,str(Path(__file__).parent))
from f023c1_splitk import read_draft_tensors, load_stages, HIDDEN, ROWS
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('pack',type=Path);p.add_argument('trace',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
if not a.output.is_dir(): p.error('output directory must already exist')
stages=load_stages(a.trace.read_bytes()); (weights,base,_),metadata=read_draft_tensors(a.pack)
def save(name,vals):
 words=array.array('H',((struct.unpack('<I',struct.pack('<f',v))[0]>>16) for v in vals))
 with (a.output/name).open('xb') as f: words.tofile(f)
save('input.bf16',stages[0]);save('weight.bf16',weights);save('base.bf16',base);save('observed.bf16',stages[1])
(a.output/'metadata.json').write_text(json.dumps({'shape_input':[ROWS,HIDDEN],'shape_weight':[512,HIDDEN],'section':metadata},indent=2)+'\n')
