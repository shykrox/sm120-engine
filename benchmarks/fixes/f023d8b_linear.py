"""Run historical DFlash2 linear witnesses serially on F023D8B binary."""
import json, subprocess, sys
from pathlib import Path
repo=Path(__file__).resolve().parents[2]
binary=repo/'engine/build/f023d8b/sm120-qwen4-cuda'
target=Path('/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer')
draft=Path('/srv/ai/models/qwen4-35b-a3b-shockem-basalt-637d4340/Qwen4-35B-A3B-Uncensored-NVFP4.basalt')
config=repo/'engine/speculative/qwen4_dflash2_config.json'
prompts=json.loads((repo/'reports/fixes/f023c1-benchmark.json').read_text())['prompts']
out=repo/'engine/build/f023d8b'
for name, item in prompts.items():
    manifest=out/f'linear-{name}.json'; log=out/f'linear-{name}.log'
    if manifest.exists() or log.exists(): raise FileExistsError(name)
    cmd=[sys.executable,'-B',str(repo/'benchmarks/fixes/f023c_run.py'),str(binary),str(target),str(draft),str(config),str(manifest),'128',*map(str,item['input_ids']),'--resident-draft-head','--timeout','1800']
    with log.open('x') as stream: subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True,cwd=repo)
    value=json.loads(log.read_text()); print(name, len(value['generated_ids']), value['decode_ms'],flush=True)
