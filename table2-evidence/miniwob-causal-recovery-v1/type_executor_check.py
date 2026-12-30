"""Synthetic browser execution check; never a policy/task-completion result."""
from pathlib import Path
import subprocess,json
from web_agent.benchmarks.browsergym_webarena import _CONTROL_SNAPSHOT_JAVASCRIPT,_clean_control_snapshot,_action_code
from web_agent.runtime.contracts import ConcreteAction,ActionType
p=Path(__file__).parent/'type-executor-check';p.mkdir(exist_ok=False)
worker=Path('/home/aiub/kiyas/table2-evidence/miniwob-feasibility/miniwob_campaign_browser.py')
log=(p/'browser.log').open('w')
proc=subprocess.Popen(['/home/aiub/kiyas/table2-envs/miniwob-feasibility/bin/python',str(worker),str(p)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True)
def rpc(op,**args):
 proc.stdin.write(json.dumps({'op':op,**args})+'\n');proc.stdin.flush();r=json.loads(proc.stdout.readline());assert r['ok'],r;return r['value']
try:
 rpc('reset',seed=3172083177,task='enter-text')
 obs=rpc('observe',name='before.png',control_script=_CONTROL_SNAPSHOT_JAVASCRIPT)
 controls=[_clean_control_snapshot(c) for c in obs['control_snapshot']['controls']]
 inputs=[c for c in controls if c['tag']=='input']
 assert len(inputs)==1
 box=inputs[0]['target_bbox'];x,y,w,h=box;checks=[]
 for i,value in enumerate(['literal "quotes" and \\ backslash','replacement text']):
  action=ConcreteAction(action_id=f'type-{i}',source_decision_id='synthetic-fixture',action_type=ActionType.TYPE,bbox=tuple(box),parameters={'target_x':x+w/2,'target_y':y+h/2,'target_bbox':box,'text':value})
  code=_action_code(action)
  code+='\nobserved_value = page.evaluate("([x,y]) => document.elementFromPoint(x,y).value", [target_x,target_y])\n'
  code+='assert observed_value == '+repr(value)+', repr(observed_value)\n'
  result=rpc('execute',code=code);assert not result['action_error'],result
  checks.append({'typed_literal':value,'browser_value_equal':True})
 rpc('observe',name='after.png')
 (p/'result.json').write_text(json.dumps({'scope':'SYNTHETIC_TYPE_EXECUTOR_CHECK_ONLY','status':'PASS','screenshot_dimensions':[obs['width'],obs['height']],'bbox':box,'checks':checks,'model_calls':0,'task_completion_claim':False},indent=2)+'\n')
finally:
 rpc('close');proc.stdin.close();proc.wait(timeout=20);log.close()
