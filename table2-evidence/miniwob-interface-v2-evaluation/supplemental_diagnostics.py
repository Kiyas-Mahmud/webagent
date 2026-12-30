"""Descriptive diagnostics only; primary scoring and analysis remain frozen."""
from pathlib import Path
from collections import Counter
import json
p=Path(__file__).resolve().parent
assert json.loads((p/'completion.json').read_text())['status']=='COMPLETE'
rows=json.loads((p/'results.json').read_text());plan=json.loads((p/'plan.json').read_text())
result={'family_completions':{},'systems':{},'memory':{}}
for task in plan['config']['evaluation_tasks']:
 result['family_completions'][task]={s:sum(r['success'] for r in rows if r['task']==task and r['system']==s) for s in plan['systems']}
for s in plan['systems']:
 normal=Counter();execution=Counter();strategies=Counter();lengths=Counter();feedback=Counter()
 for folder in p.glob('*/*/'+s):
  def ev(name):
   f=folder/'runtime'/name
   return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
  for e in ev('actions.jsonl'):
   if e['event_type']=='normal_action':
    x=e['payload'];normal[x['decision']['action_type']]+=1;execution[x['execution']['status']]+=1
  for e in ev('recoveries.jsonl'):
   if e['event_type']=='recovery_plan':strategies[e['payload']['final_decision']['strategy']]+=1
  for f in (folder/'named-recovery-outputs').glob('output-*.json'):
   r=json.loads(f.read_text());c=json.loads(r['input_suffix'].partition('\nnext_action_request: ')[0].removeprefix('\ncausal_recovery_context: '));lengths[len(c['completed_actions'])]+=1
   if c['previous_attempt']:feedback[c['previous_attempt']['stage']]+=1
 good=[r for r in rows if r.get('system')==s]
 result['systems'][s]={'normal_proposal_types':dict(normal),'normal_execution_status':dict(execution),
  'recovery_strategies':dict(strategies),'generated_context_history_lengths':dict(lengths),
  'previous_attempt_feedback_stages':dict(feedback),
  'mean_episode_seconds':sum(r['summary']['elapsed_seconds'] for r in good)/len(good)}
candidate=Counter();admitted=Counter();first=Counter();scores=[];queries=0
for f in p.glob('*/*/E3/runtime/memory_queries.jsonl'):
 for line in f.read_text().splitlines():
  e=json.loads(line)
  if e['event_type']!='post_failure_query':continue
  r=e['payload']['query_result'];queries+=1;candidate.update(r['candidate_ids']);admitted.update(r['context_candidate_ids']);first.update(r['candidate_ids'][:1]);scores.extend(r['scores'])
result['memory']={'queries':queries,'candidate_frequency':dict(candidate),'admitted_frequency':dict(admitted),
 'rank_one_frequency':dict(first),'score_range':[min(scores),max(scores)],
 'dominant_rank_one_query_fraction':first.most_common(1)[0][1]/queries}
(p/'supplemental-diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
