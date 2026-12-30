"""Audit saved matched-run evidence; never changes model outputs or actions."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from web_agent.memory.label_backed_store import LabelBackedMemoryStore
from web_agent.runtime.event_log import verify_event_log
from web_agent.runtime.contracts import canonical_sha256
from web_agent.runtime.memory_adapter import PostFailureEmbeddingRequest
p=Path(sys.argv[1]);plan=json.loads((p/'plan.json').read_text());rows=json.loads((p/'results.json').read_text())
store=LabelBackedMemoryStore('/home/aiub/kiyas/table2-evidence/p4-local-embeddings-v1')
def events(folder,name):return [json.loads(l) for l in (folder/'runtime'/name).read_text().splitlines()]
checks=[];errors=[];limitations=[];totals={'executed_normal_actions':0,'executed_recovery_actions':0,'memory_queries':0,'memory_interventions':0,'post_recovery_assessments':0}
for task in plan['tasks']:
 block=[r for r in rows if r['task']==task]
 if len(block)==1 and block[0].get('status')=='EXCLUDED_TRAIN_OVERLAP':
  assert json.loads((p/task/'overlap-audit.json').read_text())['matching_source_tasks'];continue
 assert len(block)==4 and {r['system'] for r in block}=={'E0','E1','E2','E3'}
 assert not json.loads((p/task/'overlap-audit.json').read_text())['matching_source_tasks']
 first=[];screens=[]
 for row in block:
  s=row['system'];folder=p/task/s
  if 'error' in row:errors.append({'task':task,'system':s,'error':row['error']});continue
  for stream in (folder/'runtime').glob('*.jsonl'):verify_event_log(stream)
  summary=row['summary'];assert summary['valid_for_primary'] and not summary['environment_failure']
  screens.append(hashlib.sha256((folder/'observation-1.png').read_bytes()).hexdigest())
  actions=events(folder,'actions.jsonl');normal=[e['payload'] for e in actions if e['event_type']=='normal_action'];recovery=[e['payload'] for e in actions if e['event_type']=='recovery_action']
  if s!='E0':
   assert normal, (task,s,'no normal policy output')
   d=normal[0]['decision'];first.append({k:d[k] for k in ['action_type','action_probabilities','bbox','confidence_before','parameter_hints']})
  executed_normal=sum(x['execution']['status']=='executed' for x in normal)
  executed_recovery=sum(x['execution']['status']=='executed' for x in recovery)
  totals['executed_normal_actions']+=executed_normal;totals['executed_recovery_actions']+=executed_recovery
  outcomes=json.loads((folder/'browser-outcomes.json').read_text());assert outcomes==row['environment_outcomes']
  assert row['success']==any(o['terminated'] and o['reward']>0 for o in outcomes)
  # Every actual env.step belongs to exactly one submitted normal/recovery action.
  submitted=sum(x['execution']['status'] in ['executed','error'] for x in normal+recovery)
  assert submitted==len(outcomes),(task,s,submitted,len(outcomes))
  attempts=events(folder,'recoveries.jsonl')
  totals['post_recovery_assessments']+=sum(e['event_type']=='recovery_attempt' and 'predicted_assessment' in e['payload'] for e in attempts)
  if s!='E3':assert summary['memory_queries']==summary['memory_interventions']==0
  else:
   queries=[e['payload'] for e in events(folder,'memory_queries.jsonl') if e['event_type']=='post_failure_query']
   assert len(queries)==summary['memory_queries'];totals['memory_queries']+=len(queries);totals['memory_interventions']+=summary['memory_interventions']
   for q in queries:
    result=q['query_result'];query=q['query']
    hits=store.query(result['normalized_query_embedding'],excluded_task_ids={query['task_id']})
    assert list(result['candidate_ids'])==[h.memory_id for h in hits]
    np.testing.assert_allclose(result['scores'],[h.similarity for h in hits],atol=1e-6,rtol=0)
    admitted=next((h for h in hits if h.admitted),None)
    # Independently replay the admission preconditions from causal log fields.
    expected_exclusions={}
    transition=q['embedding_request']['post_action_input']
    if admitted is not None:
     reason=None
     if admitted.strategy=='BACKTRACK':
      history=transition['post_observation']['causal_history']
      if not any(h['action_type']=='NAVIGATE' and h['execution_status']=='executed' and h['state_changed'] and not h['environment_error'] for h in history):
       reason='BACKTRACK_NO_EXECUTED_IN_EPISODE_NAVIGATION'
     execution=transition['execution_result']
     if admitted.strategy in {'RETRY','ALTERNATIVE_TARGET'} and execution['status']=='rejected' and execution['error_kind']=='parameter_resolution_rejected':
      reason='FAILED_ACTION_PARAMETERS_UNRESOLVED'
     if reason:
      expected_exclusions[admitted.memory_id]=reason
      admitted=None
    assert result['exclusion_reasons']==expected_exclusions
    assert result['reader_id'].endswith(':causal-strategy-admission-v1')
    assert result['admitted_candidate_id']==(admitted.memory_id if admitted else None)
    assert result['admitted']==(admitted is not None)
    if admitted is None:
     assert q['final_decision']==q['shadow_decision']
     assert not result['changed_strategy'] and not result['changed_target_or_parameters']
    else:
     assert q['final_decision']['strategy']==admitted.strategy

    assert result['store_manifest_sha256']==store.manifest_sha256
    request=q.get('embedding_request')
    assert request and request['post_failure_observation_id']==query['post_failure_observation_id']
    assert request['failed_action_id']==query['failed_action_id']
    # Runtime event logging redacts page text. Compare immutable identities;
    # raw canonical validation ran in EpisodeRunner before the summary existed.
    transition=request['post_action_input']
    assert transition['post_observation']['observation_id']==query['post_failure_observation_id']
    assert transition['executed_action']['action_id']==query['failed_action_id']
    assert transition['pre_observation']['observation_id']!=transition['post_observation']['observation_id']
    assert request['post_action_input_sha256']==query['post_action_input_sha256']
    assert request['checkpoint_sha256']==store.checkpoint_sha256

 assert len(set(screens))==1,(task,'reset mismatch')
 assert len(first)==3 and first[0]==first[1]==first[2],(task,'initial policy mismatch')
 checks.append({'task':task,'matched_resets':True,'matched_selected_initial_policy':True,'outcome_logs_consistent':True})
if totals['executed_recovery_actions']==0:limitations.append('No live recovery action executed: report recovery planning/rejection and null realized recovery exposure, not demonstrated recovery effectiveness.')
if totals['post_recovery_assessments']==0:limitations.append('Live post-recovery assessment not exercised; synthetic coverage is separate engineering evidence.')
audit={'status':'PASS' if not errors else 'FAIL','checks':checks,'runtime_errors':errors,'totals':totals,'limitations':limitations,'store_manifest_sha256':store.manifest_sha256,'scope':plan['scope'],'causal_validation':'Runtime canonical foreign-key validation plus replayed logged action/observation bindings; page text redacted in event logs; no claim of raw tensor regeneration from redacted logs'}
(p/'evidence-audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))
