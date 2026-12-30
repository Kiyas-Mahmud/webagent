"""Scripted positive integration check of existing resolver and browser mapper."""
from pathlib import Path
import os,json,hashlib,subprocess,traceback,datetime
import gymnasium as gym
import browsergym.miniwob
from PIL import Image
root=Path(__file__).parent
out=root/('scripted-mapped-click-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'));out.mkdir()
r={'scope':'SCRIPTED_RESOLVER_MAPPER_INTEGRATION_ONLY','model_used':False,'paper_table_status':'N/R','task':'miniwob.click-test','seed':42,'stage':'reset'}
env=None
try:
 env=gym.make('browsergym/miniwob.click-test',headless=True,action_mapping=lambda a:a)
 obs,_=env.reset(seed=42)
 screen=out/'before.png';Image.fromarray(obs['screenshot']).save(screen);screen.chmod(0o444)
 page=env.unwrapped.page;v=page.viewport_size
 # Explicit scripted target selection, never attributed to PC-01.
 box=page.get_by_role('button',name='Click Me!',exact=True).bounding_box()
 assert box is not None
 bbox=[box['x']/v['width'],box['y']/v['height'],box['width']/v['width'],box['height']/v['height']]
 h,w=obs['screenshot'].shape[:2]
 observation=dict(task_id=r['task'],goal=obs['goal'],observation_id='scripted-before',screenshot_sha256=hashlib.sha256(screen.read_bytes()).hexdigest(),screenshot_path=str(screen),width=w,height=h,url=page.url,title=page.title())
 (out/'request.json').write_text(json.dumps({'observation':observation,'scripted_bbox':bbox},indent=2)+'\n')
 r.update(stage='resolver_and_mapper',scripted_target_source='visible button locator',css_viewport=v,scripted_css_bbox=box)
 with (out/'resolver.log').open('w') as log:
  subprocess.run(['/home/aiub/kiyas/webagent/.venv/bin/python',str(root/'scripted_click_resolver.py'),str(out/'request.json'),str(out/'mapped-action.json')],env=dict(os.environ,PYTHONPATH='/home/aiub/kiyas/webagent/src'),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
 mapped=json.loads((out/'mapped-action.json').read_text());r.update(stage='browser_step',mapping=mapped)
 obs,reward,terminated,truncated,_=env.step(mapped['action_code'])
 Image.fromarray(obs['screenshot']).save(out/'after.png')
 r.update(reward=float(reward),terminated=bool(terminated),truncated=bool(truncated),action_error=obs.get('last_action_error'))
 assert reward==1 and terminated and not truncated and not obs.get('last_action_error'),r
 r.update(status='PASS',stage='complete')
except Exception as exc:
 r.update(status='FAIL',error=str(exc),traceback=traceback.format_exc())
finally:
 if env is not None:env.close()
 (out/'result.json').write_text(json.dumps(r,indent=2)+'\n')
 print(out);print(json.dumps(r,indent=2))
