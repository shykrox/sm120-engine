"""Check token parity and summarize alternated linear/DDTree runs."""
import argparse,json,re,statistics
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('logs',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
result={}
for prompt in range(1,5):
 pairs=[]
 for trial in range(3):
  pair={}
  for mode in ('linear','tree'):
   matches=sorted(a.logs.glob(f'{prompt}-{trial}-{mode}-*.log'))
   success=[]
   for path in matches:
    text=path.read_text()
    if mode=='linear':
     for line in text.splitlines():
      try: item=json.loads(line)
      except json.JSONDecodeError:continue
      if isinstance(item,dict) and 'generated_ids' in item:success.append(item)
    else:
     for line in text.splitlines():
      if 'F023D9D_WARM generation' in line and ' PASS' in line:
       ids=list(map(int,re.search(r'ids=([^ ]+)\s',line).group(1).strip(',').split(',')))
       metrics={key:float(value) for key,value in re.findall(r'(\w+_ms)=([0-9.]+)',line)}
       counts={key:int(value) for key,value in re.findall(r'(nonlinear_cycles|cycles|proposed|accepted)=([0-9]+)',line)}
       success.append({'generated_ids':ids,**counts,**metrics})
   if len(success)!=1:raise SystemExit(f'missing or duplicate {prompt}/{trial}/{mode}')
   pair[mode]=success[0]
  if pair['linear']['generated_ids']!=pair['tree']['generated_ids'] or len(pair['tree']['generated_ids'])<128:raise SystemExit('generation mismatch')
  pairs.append(pair)
 result[str(prompt)]={'pairs':pairs,'tokens_per_second_median':{mode:statistics.median(128000/pair[mode]['decode_ms'] for pair in pairs) for mode in ('linear','tree')}}
 print(prompt,result[str(prompt)]['tokens_per_second_median'])
a.output.write_text(json.dumps(result,indent=2)+'\n')
