"""Verify the frozen revised MiniWoB replication; execute only with --run."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.metadata as metadata,json,os,subprocess,sys
ROOT=Path('/home/aiub/kiyas/webagent');p=Path(__file__).resolve().parent
args=argparse.ArgumentParser();args.add_argument('--run',action='store_true');options=args.parse_args()
plan_bytes=(p/'plan.json').read_bytes();plan=json.loads(plan_bytes)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
assert sha(p/'plan.json')==(p/'plan.sha256').read_text().strip(),'frozen plan changed'
for path,h in plan['source_sha256'].items():assert sha(path)==h,('source changed',path)
assert sha(__file__)==plan['launcher_sha256'],'launcher changed'
for name,version in plan['package_versions'].items():assert metadata.version(name)==version,('model package changed',name)
browser_python='/home/aiub/kiyas/table2-envs/miniwob-feasibility/bin/python'
versions=json.loads(subprocess.check_output([browser_python,'-c','import importlib.metadata as m,json; print(json.dumps({n:m.version(n) for n in '+repr(list(plan['browser_package_versions']))+'}))'],text=True))
assert versions==plan['browser_package_versions'],'browser packages changed'
assets=plan['asset_paths'];export=Path(assets['export']);manifest=json.loads((export/'pc01_export_manifest.json').read_text())
assert sha(assets['checkpoint'])==plan['checkpoint_and_base_bindings']['checkpoint_sha256'],'checkpoint changed'
for name,record in manifest['files'].items():assert sha(export/name)==record['sha256'],('export changed',name)
base_manifest=json.loads((export/'base_snapshot_manifest.json').read_text())
for record in base_manifest['files']:assert sha(Path(assets['base_snapshot'])/record['path'])==record['sha256'],('base changed',record['path'])
mem=Path(assets['memory']);assert sha(mem/'manifest.json')==plan['store_manifest_sha256'],'memory manifest changed'
for name,h in json.loads((mem/'manifest.json').read_text())['files'].items():assert sha(mem/name)==h,('memory changed',name)
from web_agent.runtime.protocol import RuntimeProtocol,RuntimeStage
ref=plan['runtime_protocol_reference'];runtime=RuntimeProtocol(**{k:ref[k] for k in ['protocol_id','campaign_id','benchmark_id','benchmark_version','provider_id','provider_version']})
assert runtime.to_dict()==ref,'runtime protocol changed'
rng=runtime.rng_factory()
for task,expected in plan['reset_seeds'].items():
 seed=rng.seed_for_key(rng.key(task_id='miniwob.'+task,repeat_id=0,matched_seed=42,stage=RuntimeStage.RESET,decision_index=0))
 assert seed==expected['stage_reset_seed'] and seed%(2**32)==expected['browser_reset_seed']
mini=Path('/home/aiub/kiyas/table2-inputs/miniwob-plusplus')
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=mini,text=True).strip()==plan['source_commit']
assert not subprocess.check_output(['git','diff','HEAD','--','miniwob/html/miniwob'],cwd=mini,text=True),'MiniWoB task source modified'
base=p.parent
for name in ['evidence-audit.json','context-audit.json','source-verification.json']:
 assert json.loads((base/'miniwob-completion-development-v1'/name).read_text())['status']=='PASS'
assert json.loads((base/'miniwob-interface-readiness-v1/browser-smoke.json').read_text())['status']=='PASS'
analysis=json.loads((base/'miniwob-completion-development-v1/analysis.json').read_text())
assert analysis['all_included_episodes_present'] and not analysis['runtime_errors'] and not analysis['excluded_invalid_blocks']
assert json.loads((base/'table2-readiness-audit-v1/reporting-regression.json').read_text())['status']=='PASS'
original=base/'miniwob-revised-evaluation-v1/evaluation'
for name,h in json.loads((original/'artifact-manifest.json').read_text())['files'].items():assert sha(original/name)==h,('prior result changed',name)
previous=base/'miniwob-revised-replication-v1'
for name,h in json.loads((previous/'artifact-manifest.json').read_text())['files'].items():assert sha(previous/name)==h,('prior replication changed',name)
receipt={'status':'READY_FOR_FULL_CREDIT_MINIWOB_REPLICATION','checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'plan_sha256':sha(p/'plan.json'),'episodes_planned':24,'fresh_heldout_claim':False,'positive_result_required':False,'source_files_verified':len(plan['source_sha256']),'base_files_verified':len(base_manifest['files']),'remaining_performance_limits':['E1 unusable NAVIGATE predictions','model may repeat actions or emit invalid JSON','sparse training-label examples; memory benefit must be measured'], 'scoring_rule':plan['scoring_rule'],'executed':False}
(p/'readiness.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2),flush=True)
if not options.run:sys.exit(0)
# Respect other GPU work; never stop it and never overwrite an earlier run.
gpu_rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],text=True).splitlines()
# The existing remote desktop service uses the GPU but is not a model job.
active=[row for row in gpu_rows if row.strip() and row.partition(',')[2].strip() != '/usr/libexec/gnome-remote-desktop-daemon']
if active:raise SystemExit('Another GPU compute process is active; its work is preserved. Retry when it finishes.')
if any((p/name).exists() for name in ['run.log','results.json','progress.json','.started']):raise SystemExit('This replication has already started; existing evidence will not be overwritten.')
fd=os.open(p/'.started',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MINIWOB_URL='file:///home/aiub/kiyas/table2-inputs/miniwob-plusplus/miniwob/html/miniwob/',PLAYWRIGHT_BROWSERS_PATH='/home/aiub/kiyas/table2-inputs/miniwob-browsers')
with (p/'run.log').open('x') as log:subprocess.run([sys.executable,plan['runner'],str(p)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
for script in [plan['evidence_auditor'],str(p/'verify_context.py'),plan['analyzer']]:subprocess.run([sys.executable,script,str(p)],cwd=ROOT,env=env,check=True)
assert json.loads((p/'evidence-audit.json').read_text())['status']=='PASS'
assert json.loads((p/'context-audit.json').read_text())['status']=='PASS'
analysis=json.loads((p/'analysis.json').read_text())
assert analysis['all_included_episodes_present'] and not analysis['runtime_errors'] and not analysis['excluded_invalid_blocks']
receipt.update(status='REPLICATION_EXECUTED_AND_AUDITED',executed=True)
(p/'execution-completion.json').write_text(json.dumps(receipt,indent=2)+'\n')
