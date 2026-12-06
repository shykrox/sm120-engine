"""Alternate uninstrumented F009 and pinned CapyFlash TP2 short runs."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('binary',type=Path);p.add_argument('pack',type=Path);p.add_argument('output',type=Path);p.add_argument('--tokens',type=int,default=32);p.add_argument('--repetitions',type=int,default=3);a=p.parse_args()
 binary,pack=a.binary.resolve(strict=True),a.pack.resolve(strict=True); out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
 prompt='Le calcul est causal. Le calcul est causal.'
 for i in range(1,a.repetitions+1):
  order=['f009','capy'] if i%2 else ['capy','f009']
  for kind in order:
   for attempt in range(5):
    stem=out/f'{kind}-{i}-attempt-{attempt+1}'
    if kind=='f009': cmd=[sys.executable,'-B',str(ROOT/'benchmarks/mission-12/run_profile.py'),str(binary),str(pack),str(stem),'--mode','generate-f009-head','--context','10','--tokens',str(a.tokens),'--timeout','600']
    else: cmd=[sys.executable,'-B',str(ROOT/'benchmarks/mission-11/capy_reference.py'),str(pack),str(stem.with_suffix('.manifest.json')),prompt,'--tokens',str(a.tokens)]
    with stem.with_suffix('.stdout').open('x') as stdout, stem.with_suffix('.stderr').open('x') as stderr:
     rc=subprocess.run(cmd,stdout=stdout,stderr=stderr).returncode
    if rc==0:break
    if 'nonzero GPU utilization before launch' not in stem.with_suffix('.stderr').read_text() or attempt==4: raise SystemExit(f'{kind} {i} failed; evidence retained')
    time.sleep(2)
if __name__=='__main__':main()
