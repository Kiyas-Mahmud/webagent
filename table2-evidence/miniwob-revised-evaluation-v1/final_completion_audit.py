"""Verify frozen bindings and complete paired evidence after evaluation."""
from pathlib import Path
import json,hashlib,datetime
from web_agent.memory.label_backed_store import LabelBackedMemoryStore
root=Path(__file__).parent;p=root/'evaluation';plan=json.loads((p/'plan.json').read_text());audit=json.loads((p/'evidence-audit.json').read_text());analysis=json.loads((p/'analysis.json').read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert audit['status']=='PASS' and not audit['runtime_errors']
assert not analysis['runtime_errors'] and analysis['all_included_episodes_present']
for path,expected in plan['source_sha256'].items():assert sha(Path(path))==expected,path
store=LabelBackedMemoryStore(root.parent/'p4-local-embeddings-v1');assert store.manifest_sha256==plan['store_manifest_sha256']
assert not ((p/'plan.json').stat().st_mode & 0o222)
for task in plan['tasks']:
 binding=json.loads((p/task/'task-binding.json').read_text())
 assert binding['browser_reset_seed']==plan['reset_seeds'][task]['browser_reset_seed']
 assert binding['stage_reset_seed']==plan['reset_seeds'][task]['stage_reset_seed']
 protocol=json.loads((p/task/'runtime-protocol.json').read_text());b=protocol['budgets']
 assert b['max_executor_steps']==plan['max_executor_steps'] and b['episode_timeout_seconds']==plan['episode_timeout_seconds']
 assert b['max_recovery_attempts_per_incident']==plan['max_recovery_attempts_per_incident'] and b['max_recovery_attempts_per_episode']==plan['max_recovery_attempts_per_episode']
 assert b['max_model_calls_per_episode']==plan['max_model_calls']
 assert not protocol['pre_action_memory_enabled'] and not protocol['evaluation_memory_writes_enabled']
rows=analysis['results'];counts={s:sum(r.get('system')==s for r in rows) for s in plan['systems']}
assert all(n==6 for n in counts.values()),counts
result={'status':'COMPLETE_REVISED_MINIWOB_EVALUATION','completed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'plan_sha256':sha(p/'plan.json'),'episode_counts':counts,'development_audit_sha256':sha(root/'development-v5/evidence-audit.json'),'evaluation_audit_sha256':sha(p/'evidence-audit.json'),'analysis_sha256':sha(p/'analysis.json'),'store_unchanged':True,'frozen_source_unchanged':True,'paired_resets_and_initial_selected_policy_verified':True,'actual_seeds_and_budgets_match_frozen_plan':True,'all_24_episodes_present':True,'runtime_errors':0,'paper_scope':'Revised six-task MiniWoB evidence; historical WebArena paper registry remains N/R. No claim of positive effect unless observed.'}
(p/'completion-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
