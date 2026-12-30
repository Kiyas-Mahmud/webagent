"""Replay logged generation inputs against the supplied recovery decisions."""
from pathlib import Path
import json,hashlib
p=Path(__file__).parent;plan=json.loads((p/'plan.json').read_text());checks=[]
for task in plan['tasks']:
 for system in ['E2','E3']:
  folder=p/task/system
  events=[json.loads(line) for line in (folder/'runtime/recoveries.jsonl').read_text().splitlines()]
  decisions=[e['payload']['final_decision'] for e in events if e['event_type']=='recovery_plan' and e['payload']['final_decision']['strategy'] in ['REPLAN','ALTERNATIVE_TARGET'] and e['payload']['final_decision']['planned_action'] is None]
  receipts=[json.loads(f.read_text()) for f in sorted((folder/'named-recovery-outputs').glob('output-*.json'))]
  assert len(decisions)==len(receipts),(task,system,len(decisions),len(receipts))
  for decision,receipt in zip(decisions,receipts):
   suffix=receipt['input_suffix'];assert hashlib.sha256(suffix.encode()).hexdigest()==receipt['input_suffix_sha256']
   context=json.loads(suffix.removeprefix('\ncausal_recovery_context: '))
   assert context['selected_recovery_strategy']==decision['strategy']
   assert context['observed_failure_diagnosis']==decision['diagnosis']
   assert context['completed_actions'] and context['current_visible_controls']
   assert set(context)=={'schema','selected_recovery_strategy','observed_failure_diagnosis','failed_action','completed_actions','current_visible_controls'}
   if receipt['status']=='RESOLVED':
    raw=receipt['raw_response'].strip()
    if raw.startswith('```'):
     lines=raw.splitlines();assert lines[0] in ['```','```json'] and lines[-1]=='```';raw='\n'.join(lines[1:-1])
    generated=json.loads(raw)
    assert generated['action_type']==receipt['resolved']['action_type']
    if generated['action_type']=='TYPE':assert generated.get('value')==receipt['resolved']['value']
   checks.append({'task':task,'system':system,'observation':receipt['observation_id'],'status':receipt['status'],'strategy_and_diagnosis_match':True,'suffix_hash_verified':True})
(p/'context-audit.json').write_text(json.dumps({'status':'PASS','checks':checks},indent=2)+'\n');print('Context audit PASS:',len(checks),'calls')
