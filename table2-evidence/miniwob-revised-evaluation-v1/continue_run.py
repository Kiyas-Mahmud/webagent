"""Continue the authorized study after the known embedding job completes."""
from pathlib import Path
import os,json,subprocess,time,hashlib,datetime,traceback
root=Path(__file__).parent
repo=Path('/home/aiub/kiyas/webagent');helpers=Path('/home/aiub/kiyas/table2-evidence/miniwob-feasibility');store=Path('/home/aiub/kiyas/table2-evidence/p4-local-embeddings-v1')
env=dict(os.environ,PYTHONPATH=str(repo/'src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MINIWOB_URL='file:///home/aiub/kiyas/table2-inputs/miniwob-plusplus/miniwob/html/miniwob/',PLAYWRIGHT_BROWSERS_PATH='/home/aiub/kiyas/table2-inputs/miniwob-browsers')
python=str(repo/'.venv/bin/python')
def status(stage,**kw):
 r={'stage':stage,'updated_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw};(root/'execution-status.json').write_text(json.dumps(r,indent=2)+'\n');print(r,flush=True)
def launch(folder):
 with (folder/'run.log').open('w') as log:
  subprocess.run([python,str(helpers/'miniwob_campaign.py'),str(folder)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
def read_events(folder,stream):return [json.loads(l) for l in (folder/'runtime'/stream).read_text().splitlines()]
try:
 status('WAITING_FOR_KNOWN_EMBEDDING_JOB',pid=111963)
 while True:
  proc=Path('/proc/111963/cmdline')
  if not proc.exists():break
  cmd=proc.read_bytes()
  if b'p4-local-embeddings-v1/build.py' not in cmd:break
  time.sleep(2)
 if not (store/'manifest.json').exists():raise RuntimeError('Embedding job exited without final manifest; inspect build.log')
 status('RUNNING_MATCHED_DEVELOPMENT')
 dev=root/'development';dev.mkdir(exist_ok=False)
 (dev/'plan.json').write_text(json.dumps({'tasks':['click-button'],'systems':['E0','E1','E2','E3'],'campaign_id':'miniwob-label-memory-development-v1','scope':'MATCHED_DEVELOPMENT_ONLY'},indent=2)+'\n')
 launch(dev)
 results=json.loads((dev/'results.json').read_text());assert len(results)==4 and all('summary' in r for r in results),results
 assert all(not r['summary']['environment_failure'] for r in results),results
 decisions=[]
 for s in ['E1','E2','E3']:
  decisions.append(next(e['payload']['decision'] for e in read_events(dev/'click-button'/s,'actions.jsonl') if e['event_type']=='normal_action'))
 keys=['action_type','action_probabilities','bbox','confidence_before','parameter_hints']
 assert all(all(d[k]==decisions[0][k] for k in keys) for d in decisions), 'pre-action mismatch'
 screens=[(dev/'click-button'/s/'observation-1.png').read_bytes() for s in ['E0','E1','E2','E3']];assert all(s==screens[0] for s in screens),'reset screenshot mismatch'
 assert next(r for r in results if r['system']=='E2')['summary']['memory_queries']==0
 assert next(r for r in results if r['system']=='E3')['summary']['memory_queries']>0,'E3 memory path not exercised'
 manifest=json.loads((store/'manifest.json').read_text())
 for name,sha in manifest['files'].items():assert hashlib.sha256((store/name).read_bytes()).hexdigest()==sha,'memory store mutated'
 (dev/'readiness.json').write_text(json.dumps({'status':'MATCHED_DEVELOPMENT_CHECK_PASSED','first_pre_action_outputs_match':True,'initial_screenshots_match':True,'E2_memory_queries':0,'store_unchanged':True,'limits':'measured failures retained; this check does not require successful recovery or a positive effect'},indent=2)+'\n')
 status('WAITING_FOR_DEVELOPMENT_EVIDENCE_AUDIT')
 while not (dev/'completion-audit.json').exists():time.sleep(2)
 audit=json.loads((dev/'completion-audit.json').read_text())
 assert audit['ready_for_evaluation'] is True,audit
 status('FREEZING_REVISED_EVALUATION')
 prospective=json.loads((root/'prospective-plan.json').read_text());final=root/'evaluation';final.mkdir(exist_ok=False)
 sources={str(f.relative_to(repo)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((repo/'src/web_agent').rglob('*.py'))}
 for name in ['miniwob_campaign.py','miniwob_campaign_browser.py','frozen_recovery_planner_v2.py','analyze_campaign.py']:
  sources[str(helpers/name)]=hashlib.sha256((helpers/name).read_bytes()).hexdigest()
 plan={**prospective,'status':'FROZEN_BEFORE_EVALUATION','tasks':prospective['evaluation_task_families'],'campaign_id':'miniwob-table2-label-memory-evaluation-v1','scope':'REVISED_MINIWOB_TRAIN_LABEL_MEMORY_EVALUATION','seed_derivation':'registered stage-keyed seed with matched_seed42; MiniWoB reset uses modulo 2**32','store_manifest_sha256':hashlib.sha256((store/'manifest.json').read_bytes()).hexdigest(),'source_sha256':sources,'frozen_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
 (final/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');(final/'plan.json').chmod(0o444)
 status('RUNNING_REVISED_EVALUATION')
 launch(final)
 with (final/'analysis.log').open('w') as log:subprocess.run([python,str(helpers/'analyze_campaign.py'),str(final)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 status('EXECUTION_FINISHED_REQUIRES_COMPLETION_AUDIT',analysis=str(final/'analysis.json'))
except Exception as exc:
 status('STOPPED_ON_ERROR',error=str(exc),traceback=traceback.format_exc())
 raise
