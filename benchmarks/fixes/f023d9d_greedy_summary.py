"""Summarize resident greedy steady-state timing and check emitted IDs."""
import argparse,json,statistics
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('logs',type=Path);p.add_argument('tree',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
tree=json.loads(a.tree.read_text());result={}
for prompt in range(1,5):
 samples=[]
 expected=tree[str(prompt)]['pairs'][0]['tree']['generated_ids']
 for trial in range(3):
  found=[]
  for path in sorted(a.logs.glob(f'{prompt}-{trial}-*.log')):
   for line in path.read_text().splitlines():
    try:item=json.loads(line)
    except json.JSONDecodeError:continue
    if isinstance(item,dict) and 'generated_ids' in item:found.append(item)
  if len(found)!=1:raise SystemExit(f'missing or duplicate greedy {prompt}/{trial}')
  item=found[0]
  if item['generated_ids']!=expected:raise SystemExit(f'greedy IDs differ for {prompt}/{trial}')
  timings=item['decode_ms'][15:]
  if len(timings)!=112:raise SystemExit(f'not 128 emitted IDs for {prompt}/{trial}')
  samples.append({'generated_ids':item['generated_ids'],'decode_ms_after_warmup':timings,'tokens_per_second':len(timings)*1000/sum(timings)})
 result[str(prompt)]={'samples':samples,'tokens_per_second_median':statistics.median(x['tokens_per_second'] for x in samples),'warmup_decode_steps_excluded':15}
 print(prompt,result[str(prompt)]['tokens_per_second_median'])
a.output.write_text(json.dumps(result,indent=2)+'\n')
