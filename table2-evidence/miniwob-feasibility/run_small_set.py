"""Three predeclared tasks, at most three reactive attempts; no model repair."""
from pathlib import Path
import json,os,subprocess,time,hashlib,traceback
import gymnasium as gym
import browsergym.miniwob
from PIL import Image
root=Path(__file__).parent
out=Path((root/'small-set-location.txt').read_text());plan=json.loads((out/'plan.json').read_text())
results=[]
with (out/'model.log').open('w') as log:
 worker=subprocess.Popen(['/home/aiub/kiyas/webagent/.venv/bin/python',str(root/'small_set_worker.py')],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,text=True,env=dict(os.environ,PYTHONPATH='/home/aiub/kiyas/webagent/src',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'))
 try:
  for task in plan['tasks']:
   env=None;r={'task':task,'attempts':[],'completion_observed':False,'stop_reason':'attempt_budget'}
   folder=out/task;folder.mkdir()
   try:
    env=gym.make('browsergym/miniwob.'+task,headless=True,action_mapping=lambda a:a)
    obs,_=env.reset(seed=plan['environment_seed']);r['goal']=obs['goal']
    for step in range(1,plan['max_attempts_per_task']+1):
     shot=folder/f'before-{step}.png';Image.fromarray(obs['screenshot']).save(shot);shot.chmod(0o444)
     h,w=obs['screenshot'].shape[:2]
     request=dict(task_id='miniwob.'+task,goal=r['goal'],observation_id=f'{task}-{step}',screenshot_sha256=hashlib.sha256(shot.read_bytes()).hexdigest(),screenshot_path=str(shot),width=w,height=h,url=env.unwrapped.page.url,title=env.unwrapped.page.title())
     req=folder/f'request-{step}.json';res=folder/f'prediction-{step}.json';req.write_text(json.dumps(request,indent=2)+'\n')
     worker.stdin.write(json.dumps({'request':str(req),'output':str(res)})+'\n');worker.stdin.flush()
     deadline=time.monotonic()+600
     while not res.exists():
      if worker.poll() is not None:raise RuntimeError('Model worker exited; inspect model.log')
      if time.monotonic()>deadline:raise TimeoutError('Model request exceeded 600s')
      time.sleep(.2)
     pred=json.loads(res.read_text());a={'step':step,'prediction':str(res),'status':pred['status'],'action_type':pred.get('decision',{}).get('action_type'),'browser_step_called':False,'reward':None};r['attempts'].append(a)
     if pred['status']=='ERROR':raise RuntimeError(pred['error'])
     if pred['status']=='RESOLVED':
      obs,reward,terminated,truncated,_=env.step(pred['action_code'])
      a.update(browser_step_called=True,reward=float(reward),terminated=bool(terminated),truncated=bool(truncated),action_error=obs.get('last_action_error'))
      Image.fromarray(obs['screenshot']).save(folder/f'after-{step}.png')
      if terminated or truncated:
       r.update(completion_observed=bool(terminated and reward>0),stop_reason='terminated' if terminated else 'truncated');break
     # Rejection consumes a step and leaves the current observation available.
     (folder/'result.json').write_text(json.dumps(r,indent=2)+'\n')
   except Exception as exc:r.update(stop_reason='error',error=str(exc),traceback=traceback.format_exc())
   finally:
    if env is not None:env.close()
    results.append(r);(folder/'result.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
 finally:
  worker.stdin.close()
  try:worker.wait(timeout=30)
  except subprocess.TimeoutExpired:worker.terminate();worker.wait(timeout=15)
  (out/'summary.json').write_text(json.dumps({'plan':plan,'results':results},indent=2)+'\n')
print(out,flush=True)
