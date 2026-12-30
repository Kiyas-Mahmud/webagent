"""One model-selected action; no target lookup, repair, or success substitution."""
from pathlib import Path
import os,json,hashlib,subprocess,traceback,datetime
import gymnasium as gym
import browsergym.miniwob
from PIL import Image
out=Path(__file__).parent/('pc01-action-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
out.mkdir()
result={'scope':'ONE_MODEL_ACTION_FEASIBILITY_ONLY','paper_table_status':'N/R','task':'miniwob.click-test','seed':42,'model_inference_run':False,'action_executed':False,'stage':'browser_reset'}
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
  subprocess.run(['/home/aiub/kiyas/webagent/.venv/bin/python',str(Path(__file__).parent/'pc01_predict.py'),str(out/'request.json'),str(out/'prediction.json')],env=worker_env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
 prediction=json.loads((out/'prediction.json').read_text()); result.update(prediction=prediction,model_inference_run=True)
 d=prediction['decision']; result['stage']='action_mapping'
 if d['action_type'].lower()!='click':
  raise RuntimeError('Single-click feasibility adapter cannot execute selected action '+d['action_type']+'; no substitution performed')
 x,y,bw,bh=d['bbox']
 if bw<=0 or bh<=0: raise RuntimeError('Predicted bounding box has no area')
 # Browser screenshot pixels map to the full CSS viewport, including MiniWoB zoom.
 viewport=env.unwrapped.page.viewport_size
 cx=(x+bw/2)*viewport['width']; cy=(y+bh/2)*viewport['height']
 action=f'page.mouse.click({cx!r}, {cy!r})'
 result.update(css_viewport=viewport,screenshot_size=[w,h],executed_action=action,stage='browser_step')
 obs,reward,terminated,truncated,info=env.step(action)
 Image.fromarray(obs['screenshot']).save(out/'after.png')
 result.update(action_executed=True,reward=float(reward),terminated=bool(terminated),truncated=bool(truncated),action_error=obs.get('last_action_error'),stage='complete',status='ACTION_EXECUTED' if not obs.get('last_action_error') else 'ACTION_ERROR')
except Exception as exc:
 result.update(status='FAILED',error=str(exc),traceback=traceback.format_exc())
finally:
 if env is not None: env.close()
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
 print(str(out),flush=True)
 print(json.dumps(result,indent=2),flush=True)
