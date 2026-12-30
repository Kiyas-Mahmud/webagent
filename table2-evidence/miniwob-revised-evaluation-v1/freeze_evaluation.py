"""Freeze the prospective allocation and current validated implementation."""
from pathlib import Path
import json,hashlib,datetime,subprocess
from importlib.metadata import version
from web_agent.runtime.protocol import RuntimeProtocol,RuntimeStage
from web_agent.runtime.qwen2vl_pc01 import E0_ACTION_PROMPT,PARAMETER_PROVIDER_PROMPT,REGISTERED_GENERATION_KWARGS
root=Path(__file__).parent;repo=Path('/home/aiub/kiyas/webagent');helpers=root.parent/'miniwob-feasibility';store=root.parent/'p4-local-embeddings-v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
audit=json.loads((root/'development-v5/evidence-audit.json').read_text())
assert audit['status']=='PASS' and not audit['runtime_errors']
assert audit['totals']['memory_queries']>0 and audit['totals']['memory_interventions']>0
assert audit['totals']['executed_recovery_actions']>0 and audit['totals']['post_recovery_assessments']>0
prospective=json.loads((root/'prospective-plan.json').read_text());plan={**prospective,'status':'FROZEN_BEFORE_EVALUATION','campaign_id':'miniwob-table2-label-memory-evaluation-v1','scope':'REVISED_MINIWOB_TRAIN_LABEL_MEMORY_EVALUATION','tasks':prospective['evaluation_task_families']}
protocol=RuntimeProtocol(protocol_id='table2-miniwob-label-memory-v1',campaign_id=plan['campaign_id'])
f=protocol.rng_factory();seeds={}
for t in plan['tasks']:
 seed=f.seed_for_key(f.key(task_id='miniwob.'+t,repeat_id=0,matched_seed=42,stage=RuntimeStage.RESET,decision_index=0));seeds[t]={'stage_reset_seed':seed,'browser_reset_seed':seed%2**32}
plan.update(frozen_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),repeats_per_task=1,reset_seeds=seeds,store_manifest_sha256=sha(store/'manifest.json'),development_audit_sha256=sha(root/'development-v5/evidence-audit.json'),source_sha256={str(p):sha(p) for p in sorted((repo/'src/web_agent').rglob('*.py'))},package_versions={p:version(p) for p in ['torch','transformers','peft','bitsandbytes']},browser_package_versions={'browsergym-core':'0.14.3','browsergym-miniwob':'0.14.3','playwright':'1.44.0','gymnasium':'1.0.0'},decoding_parameters=REGISTERED_GENERATION_KWARGS,e0_prompt_sha256=hashlib.sha256(E0_ACTION_PROMPT.encode()).hexdigest(),parameter_prompt_sha256=hashlib.sha256(PARAMETER_PROVIDER_PROMPT.encode()).hexdigest(),recovery_prompt_sha256=sha(helpers/'recovery-planner-v2/prompt.txt'),checkpoint_and_base_bindings=json.loads((root.parent.parent/'table2-inputs/pc01-epoch6-seed42-full-v3/pc01_export_manifest.json').read_text()),timing='600s monotonic runtime budget including reset/action/inference/retrieval; model construction outside episode; MiniWoB intrinsic timeout 1000000ms, browser task setup timeout 5000ms; no latency tuning',infrastructure_failure_rule='Preserve failed runs; any invalid episode excludes its whole paired task block from primary analysis. No replacement task or model-output correction.',interpretation='Small six-task revised MiniWoB study; training-label memory. Completion differences do not establish generalization or positive recovery benefit.')
for name in ['miniwob_campaign.py','miniwob_campaign_browser.py','frozen_recovery_planner_v2.py','analyze_campaign.py']:
 plan['source_sha256'][str(helpers/name)]=sha(helpers/name)
for p in [root/'audit_run.py',Path(__file__)]:plan['source_sha256'][str(p)]=sha(p)
plan['repository_head']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip();plan['worktree_note']='Execution source bound by file hashes; existing user notebook changes preserved.'
final=root/'evaluation';final.mkdir(exist_ok=False)
(final/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');(final/'plan.json').chmod(0o444)
print('Frozen evaluation plan:',sha(final/'plan.json'))
