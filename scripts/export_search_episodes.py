"""Create RLTracer streams without modifying raw episode files."""
import json,argparse
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('data_root',type=Path);args=parser.parse_args()
root=args.data_root.resolve()
stream=root/'rltracer/monitors/file/traces/stream';stream.mkdir(parents=True,exist_ok=True)
for n in (2,4,8,16):
 for p in sorted((root/f'raw/n{n}').glob('*.json')):
  target=stream/f'n{n}-{p.stem}.jsonl'
  if target.exists():continue
  r=json.loads(p.read_text());r['run']={'work':{'step':1,'type':'eval'}}
  identity=r.get('task',{}).get('data',{}).get('name',p.stem)
  for trace in r.get('traces',[]):
   info=trace.setdefault('info',{});info['group_id']=f'n{n}:{identity}';info['evaluation']='ungraded; completion does not imply correctness'
  target.write_text(json.dumps(r)+'\n')
print('RLTracer ready:',root/'rltracer')
