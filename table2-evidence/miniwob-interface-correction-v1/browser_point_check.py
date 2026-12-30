"""Browser-only geometry regression; no checkpoint/model success claim."""
from pathlib import Path
import os,json,subprocess
from dataclasses import replace
from web_agent.benchmarks.browsergym_webarena import _CONTROL_SNAPSHOT_JAVASCRIPT,_clean_control_snapshot,_recovery_compatible_actions,_action_code
from web_agent.runtime.contracts import RuntimeTaskView,PolicyObservation,ConcreteAction,ActionType
from web_agent.runtime.recovery.strategies import build_recovery_target_evidence,build_point_target_evidence,validate_recovery_target_evidence,RecoveryResolutionError
root=Path(__file__).parent/'browser-point-check';root.mkdir(exist_ok=False)
env=dict(os.environ,MINIWOB_URL='file:///home/aiub/kiyas/table2-inputs/miniwob-plusplus/miniwob/html/miniwob/',PLAYWRIGHT_BROWSERS_PATH='/home/aiub/kiyas/table2-inputs/miniwob-browsers')
with (root/'browser.log').open('w') as log:
 p=subprocess.Popen(['/home/aiub/kiyas/table2-envs/miniwob-feasibility/bin/python','/home/aiub/kiyas/table2-evidence/miniwob-feasibility/miniwob_campaign_browser.py',str(root)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,env=env)
 def rpc(op,**kw):
  p.stdin.write(json.dumps(dict(op=op,**kw))+'\n');p.stdin.flush();v=json.loads(p.stdout.readline());assert v['ok'],v;return v['value']
 try:
  goal=rpc('reset',task='click-test',seed=42)['goal'];snap=rpc('observe',name='before.png',control_script=_CONTROL_SNAPSHOT_JAVASCRIPT)
  controls=[_clean_control_snapshot(c) for c in snap.pop('control_snapshot')['controls']]
  button=next(c for c in controls if c['tag']=='button');x,y,w,h=button['target_bbox'];bbox=(x+w*.1,y+h*.1,w*.8,h*.8)
  task=RuntimeTaskView(task_id='miniwob.click-test',goal=goal);actions=_recovery_compatible_actions(controls)
  state={'recovery_target_evidence':build_recovery_target_evidence(task=task,observation_id='obs',compatible_actions=actions)}
  obs=PolicyObservation(task_id=task.task_id,goal=goal,observation_id='obs',current_page_state=state,**snap)
  action=ConcreteAction(action_id='geometry-test',source_decision_id='synthetic',action_type=ActionType.CLICK,bbox=bbox,parameters={'target_x':x+w/2,'target_y':y+h/2,'target_bbox':list(bbox),'button':'left','click_count':1})
  try:validate_recovery_target_evidence(action,task=task,post_failure_observation=obs)
  except RecoveryResolutionError:legacy_rejected=True
  else:legacy_rejected=False
  assert legacy_rejected
  state={**state,'visible_point_targets':build_point_target_evidence(task=task,observation_id='obs',compatible_actions=actions)}
  validate_recovery_target_evidence(action,task=task,post_failure_observation=replace(obs,current_page_state=state))
  result=rpc('execute',code=_action_code(action));assert not result['action_error'];rpc('close')
 finally:p.stdin.close();p.wait(timeout=20)
 outcomes=json.loads((root/'browser-outcomes.json').read_text());assert outcomes[-1]['terminated'] and outcomes[-1]['reward']>0
 receipt={'status':'PASS','scope':'BROWSER_ONLY_SYNTHETIC_GEOMETRY_REGRESSION_NOT_MODEL_EVALUATION','legacy_exact_box_rejected':True,'corrected_point_validation_accepted':True,'action':action.to_dict(),'dom_bbox':button['target_bbox'],'outcomes':outcomes}
 (root/'result.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
