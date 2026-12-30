"""Report every revised MiniWoB task/system outcome; never impute runtime errors."""
from pathlib import Path
import json,sys,math,csv
p=Path(sys.argv[1]);rows=json.loads((p/'results.json').read_text());plan=json.loads((p/'plan.json').read_text())
by={(r['task'],r['system']):r for r in rows if 'system' in r}
assert len(by)==sum('system' in r for r in rows),'duplicate task/system result'
excluded=[r['task'] for r in rows if r.get('status')=='EXCLUDED_TRAIN_OVERLAP']
included=[t for t in plan['tasks'] if t not in excluded]
valid_tasks=[t for t in included if all((t,s) in by and 'summary' in by[t,s] and by[t,s]['summary']['valid_for_primary'] and not by[t,s]['summary']['environment_failure'] for s in plan['systems'])]
comparison=[]
for base,added in [('E1','E2'),('E2','E3')]:
 pairs=[(by[(t,base)],by[(t,added)]) for t in valid_tasks if (t,base) in by and (t,added) in by]
 valid=[(a,b) for a,b in pairs if 'summary' in a and 'summary' in b and not a['summary']['environment_failure'] and not b['summary']['environment_failure'] and a['summary']['valid_for_primary'] and b['summary']['valid_for_primary']]
 improved=sum(not a['success'] and b['success'] for a,b in valid);worsened=sum(a['success'] and not b['success'] for a,b in valid);n=len(valid);discordant=improved+worsened
 exact=min(1.,2*sum(math.comb(discordant,i) for i in range(min(improved,worsened)+1))/2**discordant) if discordant else 1.
 comparison.append({'contrast':added+' minus '+base,'paired_tasks':n,'improved':improved,'worsened':worsened,'completion_difference':(improved-worsened)/n if n else None,'exact_two_sided_p':exact if n else None})
ordered=sorted([i for i in range(2) if comparison[i]['exact_two_sided_p'] is not None],key=lambda i:comparison[i]['exact_two_sided_p']);previous=0
for rank,i in enumerate(ordered):
 previous=max(previous,min(1,(len(ordered)-rank)*comparison[i]['exact_two_sided_p']));comparison[i]['holm_p']=previous
report={'scope':plan['scope'],'memory_evidence_basis':'training dataset labels, not independent final-task verification','results':rows,'paired_contrasts':comparison,'excluded_overlap_tasks':excluded,'excluded_invalid_blocks':[t for t in included if t not in valid_tasks],'all_included_episodes_present':set(by)=={(t,s) for t in included for s in plan['systems']},'runtime_errors':[{'task':r.get('task'),'system':r.get('system'),'error':r['error']} for r in rows if 'error' in r]}
(p/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
with (p/'table2.csv').open('w') as f:
 writer=csv.writer(f);writer.writerow(['system','episodes_in_valid_paired_blocks','completed','recovery_executor_requests','memory_queries','memory_interventions','runtime_errors'])
 for system in ['E0','E1','E2','E3']:
  subset=[r for r in rows if r.get('system')==system];good=[r for r in subset if r['task'] in valid_tasks and 'summary' in r and r['summary']['valid_for_primary'] and not r['summary']['environment_failure']]
  writer.writerow([system,len(good),sum(r['success'] for r in good),sum(r['summary']['recovery_actions'] for r in good),sum(r['summary']['memory_queries'] for r in good),sum(r['summary']['memory_interventions'] for r in good),sum('error' in r for r in subset)])
print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))
