"""Run pinned CapyFlash with a retained forced-ID file and intermediate dumps."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'benchmarks/mission-06'))
from run_sglang import run_guarded

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('pack',type=Path);p.add_argument('ids',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 pack,ids=a.pack.resolve(strict=True),a.ids.resolve(strict=True);out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);(out/'dump').mkdir();name='f010-forced-'+uuid4().hex[:8];manifest=out/'manifest.json'
 rc=run_guarded(['podman','run','--rm','--name',name,'--network=none','--pull=never','--device','nvidia.com/gpu=all',
  '-v','/srv/ai/engines/capy-flash/v0.17.1:/opt/capy:ro,z','-v',f'{pack.parent}:/models:ro,z',
  '-v',f'{ROOT / "benchmarks/mission-11"}:/fixtures:ro,z','-v',f'{ROOT / "benchmarks/fixes"}:/f010:ro,z',
  '-v',f'{ids}:/f010-ids:ro,z','-v',f'{out}/dump:/dump:rw,z',
  '-e','LD_LIBRARY_PATH=/opt/capy/lib','-e','NINFER_QWEN4_VALIDATION=1','-e','NINFER_QWEN4_TFDUMP=/dump',
  '-e','NINFER_QWEN4_TFDUMP_FORCE=/f010-ids','--entrypoint','/usr/bin/python3',
  'a5f802e6a598882819d7cf72d3ce69e69fb7724042f6ed6146ce256ab877719c',
  '-B','/f010/f010_capy_client.py',f'/models/{pack.name}','Le calcul est causal. Le calcul est causal.','4'],name,manifest,timeout_seconds=600)
 data=json.loads(manifest.read_text());data['forced_ids_sha256']=hashlib.sha256(ids.read_bytes()).hexdigest();data['forced_ids']=ids.read_text().split();manifest.write_text(json.dumps(data,indent=2)+'\n');return rc
if __name__=='__main__':sys.exit(main())
