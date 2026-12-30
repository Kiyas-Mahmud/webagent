"""Synthetic invalid-block regression; not evaluation evidence."""
from pathlib import Path
import json,csv,subprocess,sys
root=Path(__file__).parent;tools=root.parent/'miniwob-feasibility';rows=[]
for task in ['valid','invalid']:
 for system in ['E0','E1','E2','E3']:
  row={'task':task,'system':system,'success':True,'summary':{'valid_for_primary':True,'environment_failure':False,'recovery_actions':0,'memory_queries':0,'memory_interventions':0}}
  if task=='invalid' and system=='E3':row={'task':task,'system':system,'error':'synthetic environment failure','success':False}
  rows.append(row)
plan={'scope':'SYNTHETIC_INVALID_BLOCK_REPORTING_TEST','tasks':['valid','invalid'],'systems':['E0','E1','E2','E3']}
counts={}
for version,filename in [('before','analyze_campaign.py'),('after','analyze_campaign_v2.py')]:
 p=root/('reporting-'+version);p.mkdir(exist_ok=False);(p/'plan.json').write_text(json.dumps(plan));(p/'results.json').write_text(json.dumps(rows))
 subprocess.run([sys.executable,str(tools/filename),str(p)],check=True,stdout=subprocess.DEVNULL)
 with (p/'table2.csv').open() as f:table=list(csv.reader(f))
 counts[version]={r[0]:int(r[1]) for r in table[1:]}
 report=json.loads((p/'analysis.json').read_text());assert report['excluded_invalid_blocks']==['invalid']
 assert all(c['paired_tasks']==1 for c in report['paired_contrasts'])
assert counts['before']=={'E0':2,'E1':2,'E2':2,'E3':1}
assert counts['after']=={'E0':1,'E1':1,'E2':1,'E3':1}
(root/'reporting-regression.json').write_text(json.dumps({'status':'PASS','scope':'SYNTHETIC_REPORTING_ONLY','denominators':counts},indent=2)+'\n');print(counts)
