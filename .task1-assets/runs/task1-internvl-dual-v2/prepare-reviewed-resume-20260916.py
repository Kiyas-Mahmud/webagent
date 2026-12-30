from pathlib import Path
from datetime import datetime,timezone
import json,shutil
from web_agent.eval.task1.core import read,write_new,file_hash,load_prepared
from web_agent.eval.task1.dual import current_binding,existing_records,update_status
from web_agent.eval.task1.profiles import ROW_IDS
root=Path('.task1-assets/runs/task1-internvl-dual-v2');old=root/'pilot';new=root/'pilot-reviewed-20260916'
prepared=Path('docs/evidence/task1-assessment-prepared-v1');requests=load_prepared(prepared)
frozen=read(root/'freeze.json');config=read('configs/eval/task1/internvl_dual_lab_paths.json')
assert current_binding(config,prepared,requests)==frozen['binding']
preserved=read('.task1-assets/qwen-v1-preservation.json')
for path,h in preserved['files'].items():assert file_hash(path)==h,path
before={str(p.relative_to(old)):file_hash(p) for p in old.rglob('*') if p.is_file()}
old_status=read(old/'status.json')
try:existing_records(old,requests,frozen['binding'])
except RuntimeError as exc:print(str(exc))
else:raise AssertionError('Expected interruption review gate')
failed=[];complete=[]
for system in ROW_IDS:
 for path in (old/system).glob('*.json'):
  if path.name=='identity.json' or path.name.endswith('.started.json'):continue
  row=read(path)
  (failed if row['status'] in ('interrupted','infrastructure_error') else complete).append(path)
assert len(complete)==1624 and len(failed)==1
f=failed[0];key=f.stem
assert f.parent.name=='agent_s2_trained' and key=='702d43ac5df4a91c9c2f3b4b45f4caf0a934bc706258976232e9873d4a8d36b0'
assert read(f)['status']=='interrupted'
new.mkdir(exist_ok=False)
copied={}
for system in ROW_IDS:
 folder=old/system
 if not (folder/'identity.json').exists():continue
 dest=new/system;dest.mkdir()
 paths=[folder/'identity.json']
 for p in complete:
  if p.parent==folder:paths.extend([p,p.with_name(p.stem+'.started.json')])
 for p in paths:
  target=dest/p.name;shutil.copy2(p,target)
  assert file_hash(target)==file_hash(p)
  copied[str(target.relative_to(new))]=file_hash(target)
for name in ('base-parameter-signature.json','trained-parameter-signature.json'):
 shutil.copy2(old/name,new/name);copied[name]=file_hash(new/name)
review={'reviewed_utc':datetime.now(timezone.utc).isoformat(),'old_run':str(old),'continuation_run':str(new),
 'decision':'User explicitly authorized one new audited attempt for the started request without a saved prediction; preserve original interrupted attempt.',
 'cause':'Previous assistant turn was interrupted; no evaluation process remains. Exact process termination mechanism not established.',
 'frozen_profile_unchanged':True,'freeze_sha256':file_hash(root/'freeze.json'),'copied_completed_predictions':1624,
 'authorized_retry':{'system':f.parent.name,'request_key':key,'old_record':str(f),'old_record_sha256':file_hash(f),
 'old_started_sha256':file_hash(f.with_name(key+'.started.json')),'old_status':'interrupted','model_calls':None,'latency_seconds':None},
 'new_requests':{'previously_unstarted':895,'explicitly_authorized_retry':1},'old_status_before_review':old_status,
 'old_files_before_review':before,'copied_files':copied,'historical_qwen_files_unchanged':len(preserved['files']),
 'reporting_requirement':'Report original interruption and retry separately; do not describe all attempts as error-free. Unknown original-call cost remains unknown.'}
write_new(root/'resume-review-20260916.json',review)
update_status(old,'interrupted_reviewed',completed_predictions=1624,interrupted=1,continuation=str(new))
update_status(new,'reviewed_resume_ready',preserved_predictions=1624,remaining_predictions=896,prior_interrupted_attempts=1)
print('Reviewed continuation prepared:',new)
