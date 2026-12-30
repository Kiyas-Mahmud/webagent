"""Resolve and map a scripted decision; no model inference."""
from pathlib import Path
import json,random,sys
from web_agent.runtime.contracts import PolicyObservation,RuntimeTaskView,PreActionDecision,ActionType
from web_agent.runtime.action_parameters import DeterministicParameterProvider,concretize
from web_agent.benchmarks.browsergym_webarena import _action_code
r=json.loads(Path(sys.argv[1]).read_text())
o=PolicyObservation(**r['observation'])
d=PreActionDecision(decision_id='scripted-click-integration',observation_id=o.observation_id,action_type=ActionType.CLICK,action_probabilities={a.value:float(a is ActionType.CLICK) for a in ActionType},bbox=tuple(r['scripted_bbox']),grounding_confidence=1.0,confidence_before=1.0,input_observation_ids=(o.observation_id,),policy_id='SCRIPTED_VISIBLE_BUTTON_INTEGRATION_ONLY',policy_version='v1')
parameters=DeterministicParameterProvider().resolve(RuntimeTaskView(task_id=o.task_id,goal=o.goal),o,d,rng=random.Random(42))
a=concretize(action_id='scripted-click-1',decision=d,parameters=parameters)
Path(sys.argv[2]).write_text(json.dumps({'decision':d.to_dict(),'parameters':parameters.to_dict(),'action':a.to_dict(),'action_code':_action_code(a)},indent=2)+'\n')
