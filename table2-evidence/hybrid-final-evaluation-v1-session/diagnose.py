"""Post-run diagnostics only. Never supplies input to policy/planner or edits episodes."""
from pathlib import Path
import json
from collections import Counter
root=Path('/home/aiub/kiyas/table2-evidence/miniwob-hybrid-final-selective-memory-v1')
out=Path(__file__).parent
assert (root/'completion.json').is_file(), 'Only diagnose a finished run'
rows=json.loads((root/'results.json').read_text())
def events(folder,stream):
    path=folder/'runtime'/stream
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
def j(path):return json.loads(path.read_text())
diagnostics=[]
for row in rows:
    if 'system' not in row:continue
    folder=root/row['task']/f"repeat-{row['repeat_id']}"/row['system']
    actions=[j(p) for p in sorted((folder/'hybrid-action-records').glob('*.json'))]
    executed=[a for a in actions if a['execution']['status']=='executed']
    receipts=[j(p) for p in sorted((folder/'hybrid-normal-outputs').glob('*.json'))]
    recovered=[j(p) for p in sorted((folder/'named-recovery-outputs').glob('*.json'))]
    rec_events=events(folder,'recoveries.jsonl')
    continuations=[e['payload'] for e in rec_events if e['event_type']=='hybrid_continuation']
    assessments=[e['payload']['predicted_assessment'] for e in rec_events if e['event_type']=='recovery_attempt' and 'predicted_assessment' in e['payload']]
    effects=[e['payload'] for e in rec_events if e['event_type']=='observable_step_progress']
    queries=[e['payload'] for e in events(folder,'memory_queries.jsonl') if e['event_type']=='post_failure_query']
    observed=[j(p) for p in folder.glob('observation-*.json')]
    typing=[]
    for a in executed:
        if a['action']['action_type']!='TYPE':continue
        action=a['action']; step=a['execution']['executor_step']
        post=[o for o in observed if o.get('prior_action_id')==action['action_id']]
        matches=[c for o in post for c in o['page_state'].get('visible_controls',[])
            if c.get('value')==action['parameters']['text'] and c.get('target_bbox')==action.get('bbox')]
        typing.append({'action_id':action['action_id'],'executor_step':step,'recovery':bool(action.get('recovery_attempt_id')),
            'observed_exact_value':bool(matches),'later_executed_action':any(b['execution']['executor_step']>step for b in executed)})
    candidate=Counter(x for q in queries for x in q['query_result']['candidate_ids'])
    exposed=[]
    for r in recovered:
        before,sep,_=r.get('input_suffix','').partition('\nnext_action_request: ')
        if not sep:continue
        ctx=json.loads(before.removeprefix('\ncausal_recovery_context: '))
        if ctx.get('retrieved_training_examples'):
            exposed.append({'observation_id':r['observation_id'],'examples':len(ctx['retrieved_training_examples'])})
    normal_errors=Counter((r.get('failure_stage','')+':'+str(r.get('diagnostic_code') or r.get('error_type'))) for r in receipts if r['status']!='RESOLVED')
    rec_errors=Counter(e['payload']['plan'].get('rejection_stage','')+':'+str(e['payload']['plan'].get('rejection_code'))
        for e in rec_events if e['event_type']=='recovery_plan' and e['payload']['plan']['resolution_status']=='REJECTED')
    value={'task':row['task'],'system':row['system'],'repeat_id':row['repeat_id'],'success':row['success'],
        'summary':row.get('summary'),'error':row.get('error'),'normal_proposals':len(receipts),
        'normal_resolved':sum(r['status']=='RESOLVED' for r in receipts),
        'normal_rejection_stages':dict(normal_errors),'recovery_rejection_stages':dict(rec_errors),
        'execution_status':dict(Counter(a['execution']['status'] for a in actions)),
        'executed_actions':[{'type':a['action']['action_type'],'step':a['execution']['executor_step'],
            'recovery':bool(a['action'].get('recovery_attempt_id')),'action_id':a['action']['action_id']} for a in executed],
        'parameter_failures':[a.get('parameter_error') for a in actions if a.get('parameter_error')],
        'browser_errors':[a['execution'].get('message') for a in actions if a['execution']['status']!='executed'],
        'typing':typing,'learned_assessments':len(assessments),
        'negative_learned_assessments':sum(not a['predicted_failure_resolved'] and not a['predicted_progress'] for a in assessments),
        'observable_effects':effects,'continuation_events':continuations,
        'continued_after_exhaustion':sum(c['next']=='normal' and c['incident_status'] in {'exhausted_unresolved','unresolved_episode_allowance_exhausted'} for c in continuations),
        'memory_queries':len(queries),'memory_generation_exposures':exposed,'candidate_occurrences':dict(candidate),
        'context_admissions':sum(bool(q['final_decision']['memory_experiences']) for q in queries),
        'empty_memory_fallbacks':sum(not q['final_decision']['memory_experiences'] for q in queries)}
    diagnostics.append(value)
(out/'episode-diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
print(json.dumps([{k:d[k] for k in ['task','system','success','normal_proposals','normal_resolved','execution_status','typing','learned_assessments','continued_after_exhaustion','memory_queries','context_admissions','empty_memory_fallbacks']} for d in diagnostics],indent=2))
