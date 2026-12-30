"""Read-only post-run summaries, separate from producing evidence and analysis."""
from pathlib import Path
from collections import Counter
import json
root=Path('/home/aiub/kiyas/table2-evidence/miniwob-hybrid-final-selective-memory-v1')
out=Path(__file__).parent
assert (root/'completion.json').is_file()
rows=json.loads((root/'results.json').read_text())
diagnostics=json.loads((out/'episode-diagnostics.json').read_text())
plan=json.loads((root/'plan.json').read_text())
by_system={}
for system in plan['systems']:
 ds=[d for d in diagnostics if d['system']==system]
 by_system[system]={
  'episodes':len(ds),'completed':sum(d['success'] for d in ds),
  'normal_proposals':sum(d['normal_proposals'] for d in ds),
  'normal_resolved':sum(d['normal_resolved'] for d in ds),
  'executed_action_types':dict(Counter(a['type'] for d in ds for a in d['executed_actions'])),
  'normal_rejections':dict(sum((Counter(d['normal_rejection_stages']) for d in ds),Counter())),
  'recovery_rejections':dict(sum((Counter(d['recovery_rejection_stages']) for d in ds),Counter())),
  'terminal_reasons':dict(Counter(d['summary']['terminal_reason'] for d in ds if d['summary'])),
  'learned_assessments':sum(d['learned_assessments'] for d in ds),
  'negative_learned_assessments':sum(d['negative_learned_assessments'] for d in ds),
  'continued_after_exhaustion':sum(d['continued_after_exhaustion'] for d in ds),
  'memory_queries':sum(d['memory_queries'] for d in ds),
  'memory_generation_exposures':sum(len(d['memory_generation_exposures']) for d in ds),
  'context_admissions':sum(d['context_admissions'] for d in ds),
  'empty_memory_fallbacks':sum(d['empty_memory_fallbacks'] for d in ds),
  'no_query_episodes':sum(not d['memory_queries'] for d in ds)}
family=[]
for task in dict.fromkeys(b['task'] for b in plan['blocks']):
 family.append({'task':task,**{s:{'completed':sum(r['success'] for r in rows if r.get('system')==s and r['task']==task),'episodes':sum(r.get('system')==s and r['task']==task for r in rows)} for s in plan['systems']}})
queries=[]
for path in root.glob('*/repeat-*/H3/runtime/memory_queries.jsonl'):
 queries.extend(e['payload'] for l in path.read_text().splitlines() if (e:=json.loads(l))['event_type']=='post_failure_query')
candidates=Counter(x for q in queries for x in q['query_result']['candidate_ids'])
exclusions=Counter(reason for q in queries for reason in q['query_result'].get('exclusion_reasons',{}).values())
threshold=json.loads((Path(plan['config']['asset_paths']['memory'])/'manifest.json').read_text()).get('admission_threshold')
# All side-by-side saved generations are compared without changing their inputs.
parity=[]
for b in plan['blocks']:
 folder=root/b['task']/f"repeat-{b['repeat_id']}"
 for kind in ('hybrid-normal-outputs','named-recovery-outputs'):
  a=sorted((folder/'H2'/kind).glob('*.json')); z=sorted((folder/'H3'/kind).glob('*.json'))
  for left,right in zip(a,z):
   x=json.loads(left.read_text()); y=json.loads(right.read_text())
   parity.append({'task':b['task'],'repeat_id':b['repeat_id'],'kind':kind,'left':str(left),'right':str(right),
    'prompt_equal':x.get('prompt_sha256') is not None and x.get('prompt_sha256')==y.get('prompt_sha256'),'suffix_equal':x.get('input_suffix')==y.get('input_suffix'),
    'raw_equal':x.get('raw_response')==y.get('raw_response'),
    'screenshot_equal':x.get('observation',{}).get('screenshot_sha256',x.get('screenshot_sha256'))==y.get('observation',{}).get('screenshot_sha256',y.get('screenshot_sha256'))})
  if len(a)!=len(z): parity.append({'task':b['task'],'repeat_id':b['repeat_id'],'kind':kind,'unmatched_counts':[len(a),len(z)]})
report={'systems':by_system,'families':family,'memory':{'queries':len(queries),'candidate_occurrences':dict(candidates),'applicability_exclusion_reasons':dict(exclusions),'admission_threshold':threshold,'candidate_scores':[q['query_result']['scores'] for q in queries]},'paired_generation_records':len(parity),'equal_generation_records':sum(all(p.get(k,False) for k in ('prompt_equal','suffix_equal','raw_equal','screenshot_equal')) for p in parity)}
(out/'outcome-diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')
(out/'h2-h3-generation-comparison.json').write_text(json.dumps(parity,indent=2)+'\n')
print(json.dumps(report,indent=2))
