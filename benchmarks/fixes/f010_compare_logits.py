"""Compare forced-history F009 JSON logits to CapyFlash TFDUMP float32 NPY."""
import argparse
import array
import ast
import json
import math
from pathlib import Path
import struct
import sys


def npy(path):
 with path.open('rb') as f:
  if f.read(6)!=b'\x93NUMPY': raise ValueError('not NPY')
  major,minor=f.read(2)
  size=struct.unpack('<H' if major==1 else '<I',f.read(2 if major==1 else 4))[0]
  header=ast.literal_eval(f.read(size).decode('latin1').strip())
  if header['descr'] not in ('<f4','=f4','|f4') or header['fortran_order']: raise ValueError(str(header))
  values=array.array('f'); values.frombytes(f.read())
  if sys.byteorder!='little': values.byteswap()
  return values,header


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('f009',type=Path);p.add_argument('capy',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 x=json.loads(a.f009.read_text()); ref,header=npy(a.capy); y=x['last_logits']
 if len(y)!=len(ref) or len(y)!=248320: raise ValueError(f'wrong shapes {len(y)} {header}')
 n=len(y);diff=[u-v for u,v in zip(y,ref)]
 top=lambda z:sorted(range(n),key=lambda i:z[i],reverse=True)[:5]
 a_top,b_top=top(y),top(ref);ma=max(y);mb=max(ref)
 logza=ma+math.log(sum(math.exp(v-ma) for v in y));logzb=mb+math.log(sum(math.exp(v-mb) for v in ref))
 kl=sum(math.exp(u-logza)*((u-logza)-(v-logzb)) for u,v in zip(y,ref))
 out={'input_ids':x['token_ids'],'f009_top5':[[i,y[i]] for i in a_top],'capy_top5':[[i,ref[i]] for i in b_top],
      'top1_match':a_top[0]==b_top[0],'top5_overlap':len(set(a_top)&set(b_top)),
      'f009_top1_margin':y[a_top[0]]-y[a_top[1]],'capy_top1_margin':ref[b_top[0]]-ref[b_top[1]],
      'logits_count':n,'rms':math.sqrt(sum(d*d for d in diff)/n),'max_abs':max(map(abs,diff)),
      'kl_f009_to_capy':kl,'capy_dtype':header['descr'],'scope':'forced history; Capy BF16 logits widened to FP32; cache and execution paths differ'}
 a.output.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
