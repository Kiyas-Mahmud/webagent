from pathlib import Path
import json,hashlib,traceback,importlib.metadata as metadata
import gymnasium as gym
import browsergym.miniwob
from PIL import Image
out=Path(__file__).parent
result={'scope':'SCRIPTED_BROWSER_FEASIBILITY_ONLY','model_used':False,'paper_table_status':'N/R','task':'miniwob.click-test','seed':42,'packages':{p:metadata.version(p) for p in ['browsergym-core','browsergym-miniwob','playwright','gymnasium']},'miniwob_commit':'7fd85d71a4b60325c6585396ec4f48377d049838'}
env=None
try:
 env=gym.make('browsergym/miniwob.click-test',headless=True,action_mapping=lambda action:action)
 resets=[]
 runs=[]
 for repeat in range(2):
  obs,info=env.reset(seed=42)
  screenshot=obs['screenshot']
  Image.fromarray(screenshot).save(out/f'reset-{repeat}.png')
  bbox=env.unwrapped.page.get_by_role('button',name='Click Me!',exact=True).bounding_box()
  resets.append({'goal':obs['goal'],'screenshot_shape':list(screenshot.shape),'screenshot_sha256':hashlib.sha256(screenshot.tobytes()).hexdigest(),'button_bbox':bbox})
  obs,reward,terminated,truncated,info=env.step("page.get_by_role('button', name='Click Me!', exact=True).click()")
  runs.append({'reward':float(reward),'terminated':bool(terminated),'truncated':bool(truncated),'action_error':obs.get('last_action_error')})
  assert reward==1.0 and terminated and not truncated,runs[-1]
 result.update(resets=resets,runs=runs,reset_goal_and_button_match=resets[0]['goal']==resets[1]['goal'] and resets[0]['button_bbox']==resets[1]['button_bbox'],reset_screenshot_match=resets[0]['screenshot_sha256']==resets[1]['screenshot_sha256'],chromium_version=env.unwrapped.page.context.browser.version)
 assert result['reset_goal_and_button_match']
 result['status']='PASS'
except Exception as e:
 result.update(status='FAIL',error=str(e),traceback=traceback.format_exc())
finally:
 if env is not None:env.close()
 (out/'browser-result.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
