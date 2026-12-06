"""Compare two resident F011 traces and CapyFlash attested residuals."""
import argparse
import json
import math
from pathlib import Path
import struct
from f010_compare_logits import npy


def values(bits):
 return [struct.unpack('<f',struct.pack('<I',w))[0] for w in bits]

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('reference',type=Path);p.add_argument('candidate',type=Path);p.add_argument('capy_dump',type=Path);p.add_argument('output',type=Path);p.add_argument('--attestation',type=Path,required=True);a=p.parse_args()
 ref=json.loads(a.reference.read_text()); cand=json.loads(a.candidate.read_text()); attest=json.loads(a.attestation.read_text())
 if ref['token_ids']!=cand['token_ids'] or ref['token_ids']!=attest['prompt_ids'] or ref['position']!=len(ref['token_ids'])-1:raise ValueError('input or position mismatch')
 if len(ref['layers'])!=40 or len(cand['layers'])!=40:raise ValueError('expected 40 layers')
 records=[]
 for i,(r,c) in enumerate(zip(ref['layers'],cand['layers'])):
  if r['layer']!=i or c['layer']!=i or len(r['residual_f32_bits'])!=8192 or len(c['residual_f32_bits'])!=8192:raise ValueError('invalid layer shape or order')
  capy,h=npy(a.capy_dump/f'hidden/L{i:02}/p{ref["position"]:06}.npy')
  if len(capy)!=8192 or h['shape']!=(8192,):raise ValueError('invalid Capy residual')
  x=values(r['residual_f32_bits']); delta=[u-v for u,v in zip(x,capy)]; den=sum(v*v for v in capy)
  records.append({'layer':i,'gpu':r['device'],'f009_f011_bitwise_equal':r['residual_f32_bits']==c['residual_f32_bits'],
                  'capy_relative_l2':math.sqrt(sum(d*d for d in delta)/den) if den else None,
                  'capy_max_abs':max(map(abs,delta))})
 result={'position':ref['position'],'input_ids':ref['token_ids'],'f009_f011_logits_bitwise_equal':ref['last_logits_f32_bits']==cand['last_logits_f32_bits'],
         'first_bit_difference_f009_f011':next((r['layer'] for r in records if not r['f009_f011_bitwise_equal']),None),
         'scope':'Capy eager prefill and F009/F011 resident single-token prefill; Capy residuals and ID attestation are separate runs of the same prompt; matching post-MoE tap; scheduling and precision differ', 'layers':records}
 a.output.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
