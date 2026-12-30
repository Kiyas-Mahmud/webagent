"""One model-selected action; no target lookup, repair, or success substitution."""
from pathlib import Path
import os,json,hashlib,subprocess,traceback,datetime
import gymnasium as gym
import browsergym.miniwob
from PIL import Image
out=Path(__file__).parent/('pc01-live-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
out.mkdir()
result={'scope':'LIVE_SINGLE_ATTEMPT_FEASIBILITY_ONLY','paper_table_status':'N/R','task':'miniwob.click-test','seed':42,'model_inference_run':False,'action_executed':False,'stage':'browser_reset'}
env=None
try:
 env=gym.make('browsergym/miniwob.click-test',headless=True,action_mapping=lambda action:action)
 obs,_=env.reset(seed=42)
 screen=out/'before.png'; Image.fromarray(obs['screenshot']).save(screen); screen.chmod(0o444)
 h,w=obs['screenshot'].shape[:2]
 request=dict(task_id='miniwob.click-test',goal=obs['goal'],observation_id='miniwob-pre-0',screenshot_sha256=hashlib.sha256(screen.read_bytes()).hexdigest(),screenshot_path=str(screen),width=w,height=h,url=env.unwrapped.page.url,title=env.unwrapped.page.title())
 (out/'request.json').write_text(json.dumps(request,indent=2)+'\n')
 result['stage']='checkpoint_loading_and_prediction'
 worker_env=dict(os.environ,PYTHONPATH='/home/aiub/kiyas/webagent/src',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 with (out/'model.log').open('w') as log:
  subprocess.run(['/home/aiub/kiyas/webagent/.venv/bin/python',str(Path(__file__).parent/'pc01_live_worker.py'),str(out/'request.json'),str(out/'prediction.json')],env=worker_env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
 prediction=json.loads((out/'prediction.json').read_text()); result.update(prediction=prediction,model_inference_run=True)
 result['attempted_steps']=1
 result['stage']='parameter_resolution'
 if prediction['status']=='REJECTED':
  result.update(status='ACTION_REJECTED',rejected_steps=1,action_executed=False,reward=None,termination_observed=False)
  # A rejection consumes the sole attempt budget without a substituted browser action.
  env.unwrapped.page.screenshot(path=str(out/'after-rejection.png'))
 elif prediction['status']=='RESOLVED':
  action=prediction['action_code']
  result.update(executed_action=action,stage='browser_step',rejected_steps=0)
  obs,reward,terminated,truncated,info=env.step(action)
  Image.fromarray(obs['screenshot']).save(out/'after.png')
  result.update(action_executed=True,reward=float(reward),terminated=bool(terminated),truncated=bool(truncated),action_error=obs.get('last_action_error'),stage='complete',status='ACTION_EXECUTED' if not obs.get('last_action_error') else 'ACTION_ERROR')
 else:
  raise RuntimeError('Unexpected resolver status')

except Exception as exc:
 result.update(status='FAILED',error=str(exc),traceback=traceback.format_exc())
finally:
 if env is not None: env.close()
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
 print(str(out),flush=True)
 print(json.dumps(result,indent=2),flush=True)
