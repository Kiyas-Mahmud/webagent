from web_agent.benchmarks.miniwob_support import raw_reward_outcome
from pathlib import Path
import sys,json,hashlib,traceback
import gymnasium as gym
import browsergym.miniwob
from PIL import Image
root=Path(sys.argv[1]);root.mkdir(exist_ok=True);env=None;terminal=False;events=[]
def capture(path):
 obs=env.unwrapped._get_obs();Image.fromarray(obs['screenshot']).save(path);path.chmod(0o444)
 h,w=obs['screenshot'].shape[:2]
 return dict(screenshot_path=str(path),screenshot_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),width=w,height=h,url=env.unwrapped.page.url,title=env.unwrapped.page.title())
for line in sys.stdin:
 try:
  q=json.loads(line);op=q['op']
  if op=='reset':
   if env:env.close()
   env=gym.make('browsergym/miniwob.'+q.get('task','click-button'),headless=True,action_mapping=lambda a:a)
   obs,_=env.reset(seed=q['seed'] % (2**32));terminal=False;r={'goal':obs['goal']}
  elif op=='observe':
   r=capture(root/q['name'])
   if q.get('control_script'):r['control_snapshot']=env.unwrapped.page.evaluate(q['control_script'])
  elif op=='execute':
   obs,reward,term,trunc,info=env.step(q['code']);terminal=bool(term or trunc);events.append(raw_reward_outcome(reward=reward,terminated=term,truncated=trunc,info=info))
   r={'action_error':obs.get('last_action_error','')}
  elif op=='terminal':r={'terminate':terminal}
  elif op=='close':
   if env:env.close()
   env=None;(root/'browser-outcomes.json').write_text(json.dumps(events,indent=2)+'\n');r={}
  else:raise ValueError(op)
  print(json.dumps({'ok':True,'value':r}),flush=True)
 except Exception as exc:print(json.dumps({'ok':False,'error':str(exc),'traceback':traceback.format_exc()}),flush=True)
