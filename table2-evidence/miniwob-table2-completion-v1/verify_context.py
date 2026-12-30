"""Replay logged generation inputs against the supplied recovery decisions."""
from pathlib import Path
import json,hashlib
def log_matches(raw, logged):
 if isinstance(logged,dict) and set(logged)=={'redacted','sha256'} and logged['redacted'] is True:
  return not isinstance(raw,(dict,list)) and hashlib.sha256(str(raw).encode()).hexdigest()==logged['sha256']
 if isinstance(raw,dict) and isinstance(logged,dict):
  return set(raw)==set(logged) and all(log_matches(raw[k],logged[k]) for k in raw)
 if isinstance(raw,list) and isinstance(logged,list):
  return len(raw)==len(logged) and all(log_matches(a,b) for a,b in zip(raw,logged))
 return raw==logged
assert log_matches('input',{'redacted':True,'sha256':hashlib.sha256(b'input').hexdigest()})
assert not log_matches('other',{'redacted':True,'sha256':hashlib.sha256(b'input').hexdigest()})
assert log_matches([],[]) and not log_matches([{}],[])
assert log_matches(0.243976, {'redacted':True,'sha256':hashlib.sha256(str(0.243976).encode()).hexdigest()})
assert not log_matches(0.243977, {'redacted':True,'sha256':hashlib.sha256(str(0.243976).encode()).hexdigest()})
p=Path(__file__).parent;plan=json.loads((p/'plan.json').read_text());checks=[]
for task in plan['tasks']:
 for system in ['E2','E3']:
  folder=p/task/system
  events=[json.loads(line) for line in (folder/'runtime/recoveries.jsonl').read_text().splitlines()]
  decisions=[e['payload']['final_decision'] for e in events if e['event_type']=='recovery_plan' and e['payload']['final_decision']['strategy'] in ['REPLAN','ALTERNATIVE_TARGET'] and e['payload']['final_decision']['planned_action'] is None]
  receipts=[json.loads(f.read_text()) for f in sorted((folder/'named-recovery-outputs').glob('output-*.json'))]
  assert len(decisions)==len(receipts),(task,system,len(decisions),len(receipts))
  previous=None
  for decision,receipt in zip(decisions,receipts):
   suffix=receipt['input_suffix'];assert hashlib.sha256(suffix.encode()).hexdigest()==receipt['input_suffix_sha256']
   context_text, separator, request_text=suffix.partition('\nnext_action_request: ')
   assert separator
   request=json.loads(request_text)
   context=json.loads(context_text.removeprefix('\ncausal_recovery_context: '))
   assert set(request)=={'schema','current_goal','instruction','previous_generation_rejection'}
   assert request['schema']=='causal-next-action-feedback-v1'
   assert hashlib.sha256(request['instruction'].encode()).hexdigest()==plan['step_request_instruction_sha256']
   assert request['current_goal']==json.loads((p/task/'task-binding.json').read_text())['task']['goal']
   key=(decision['incident_id'],receipt['observation_id'])
   expected_error=previous[1] if previous is not None and previous[0]==key else None
   assert request['previous_generation_rejection']==expected_error
   previous=(key,receipt['error']) if receipt['status']=='REJECTED' else None

   assert context['selected_recovery_strategy']==decision['strategy']
   assert context['observed_failure_diagnosis']==decision['diagnosis']
   assert context['completed_actions']
   # Empty discovery is a possible observation, not evidence of omitted input.
   # Compare against the actual logged observation instead of assuming nonempty.
   observations=[]; actions={}
   def collect(value):
    if isinstance(value,dict):
     if value.get('record_type')=='PolicyObservation' and value.get('observation_id')==receipt['observation_id']:
      observations.append(value)
     if value.get('record_type')=='ConcreteAction':actions[value['action_id']]=value
     for child in value.values():collect(child)
    elif isinstance(value,list):
     for child in value:collect(child)
   for stream in (folder/'runtime').glob('*.jsonl'):
    for line in stream.read_text().splitlines():collect(json.loads(line)['payload'])
   assert observations, receipt['observation_id']
   fields=('tag','role','input_type','name','text','target_bbox','candidate_options','destination','clickable','link_like')
   for observation in observations:
    expected=[{k:c[k] for k in fields if k in c} for c in observation['current_page_state'].get('visible_controls',[])]
    assert log_matches(context['current_visible_controls'],expected), 'generation control context differs from observed controls'
    assert receipt['screenshot_sha256']==observation['screenshot_sha256']
    history=observation['causal_history']
    expected_history=[{k:e[k] for k in ('action_type','execution_status','state_changed','environment_error')} for e in history]
    assert context['completed_actions']==expected_history
    latest=actions[history[-1]['action_id']]
    assert log_matches(context['failed_action'],{k:latest[k] for k in ('action_type','bbox','parameters')})

   base_keys={'schema','selected_recovery_strategy','observed_failure_diagnosis','failed_action','completed_actions','current_visible_controls'}
   experiences=decision.get('memory_experiences',[])
   if experiences:
    assert system=='E3'
    assert set(context)==base_keys|{'retrieved_training_examples','memory_usage'}
    assert log_matches(context['retrieved_training_examples'],experiences)
    assert context['schema']=='causal-recovery-with-train-examples-v1'
   else:
    assert set(context)==base_keys

   if receipt['status']=='RESOLVED':
    raw=receipt['raw_response'].strip()
    if raw.startswith('```'):
     lines=raw.splitlines();assert lines[0] in ['```','```json'] and lines[-1]=='```';raw='\n'.join(lines[1:-1])
    generated=json.loads(raw)
    assert generated['action_type']==receipt['resolved']['action_type']
    if generated['action_type']=='TYPE':assert generated.get('value')==receipt['resolved']['value']
   checks.append({'task':task,'system':system,'observation':receipt['observation_id'],'status':receipt['status'],'visible_control_count':len(context['current_visible_controls']),'next_action_request_verified':True,'previous_generation_rejection':request['previous_generation_rejection'],'observed_context_matches':True,'strategy_and_diagnosis_match':True,'suffix_hash_verified':True})
(p/'context-audit.json').write_text(json.dumps({'status':'PASS','audit_version':'observed-context-replay-v2','checks':checks,'limitation':'Development context exposure is not proof of action change or completion benefit.'},indent=2)+'\n');print('Context audit PASS:',len(checks),'calls')
