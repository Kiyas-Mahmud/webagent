"""Task-1 verification only: no model loading, actions, training or memory writes."""
from pathlib import Path
import datetime
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import subprocess

from web_agent.eval.table2.miniwob_study import verify_assets, runtime_protocol, sha, write_json
from web_agent.runtime.protocol import RuntimeStage
from web_agent.runtime.contracts import TaskSpecification
from web_agent.benchmarks.browsergym_miniwob import MiniWoBAdapter
from web_agent.memory.miniwob_overlap import MiniWoBOverlapAudit
from web_agent.memory.label_backed_store import LabelBackedMemoryStore

ROOT=Path('/home/aiub/kiyas/webagent')
OUT=Path(__file__).resolve().parent
config=json.loads((ROOT/'configs/eval/table2/miniwob_development_v6.json').read_text())
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def jobs():
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True).strip()
    rows=[]
    for row in subprocess.check_output(['ps','-eo','pid,etime,stat,args'],text=True).splitlines():
        if any(s in row for s in ['ipykernel_launcher','torchrun','miniwob_worker','run_table2_', 'train.py']): rows.append(row.strip())
    return {'captured_at':now(),'gpu':gpu,'relevant_processes':rows}

write_json(OUT/'jobs-before.json',jobs())
bindings=verify_assets(config)
expected=config['checkpoint_and_base_bindings']
assert sha(Path(config['full_run_directory'])/'report.json')==expected['report_sha256']
assert sha(config['run_contract'])==expected['run_contract_sha256']
store=LabelBackedMemoryStore(config['asset_paths']['memory'])
assert len(store._rows)==1974 and store._vectors.shape==(1974,768)
assert not store._vectors.flags.writeable and not store.write_enabled
write_json(OUT/'asset-verification.json',{'status':'PASS','verified_at':now(),
    'asset_sha256':bindings,'memory_rows':len(store._rows),'memory_shape':list(store._vectors.shape),
    'memory_threshold':store.threshold,'memory_top_k':3,'memory_write_enabled':store.write_enabled,
    'model_loaded':False,'checkpoint_seed':42,'checkpoint_epoch':6,
    'model_packages':{n:metadata.version(n) for n in config['package_versions']},
    'browser_packages':config['browser_package_versions'],'python':platform.python_version(),
    'architecture':platform.machine()})
print('Assets, package identities and 1,974 read-only vectors: PASS',flush=True)

names=['click-button','enter-text','click-test','click-button-sequence','enter-text-2','click-tab-2']
seed_namespace='miniwob-label-memory-development-v5'
protocol=runtime_protocol(seed_namespace);rng=protocol.rng_factory();blocks=[]
for name in names:
    seed=rng.seed_for_key(rng.key(task_id='miniwob.'+name,repeat_id=0,matched_seed=42,
        stage=RuntimeStage.RESET,decision_index=0))
    path=Path(config['miniwob_source'])/'miniwob/html/miniwob'/f'{name}.html'
    assert path.is_file(),name
    blocks.append({'task':name,'repeat_id':0,'stage_reset_seed':seed,
        'browser_reset_seed':seed%(2**32),'task_html_path':str(path),'task_html_sha256':sha(path)})
systems={
    'H0':{'trained_advice':False,'learned_recovery':False,'memory':False},
    'H1':{'trained_advice':True,'learned_recovery':False,'memory':False},
    'H2':{'trained_advice':True,'learned_recovery':True,'memory':False},
    'H3':{'trained_advice':True,'learned_recovery':True,'memory':True}}
candidate={'schema':'table2.hybrid-development-scope.v1','profile':'miniwob-hybrid-dev-v1',
    'scope':'development_only','frozen_before_model_outcomes_at':now(),'systems':systems,
    'blocks':blocks,'episodes_planned':24,'model_seed':42,
    'seed_namespace':seed_namespace,'seed_note':'Existing stage-seed mechanism retained for comparable original four resets; profile identity is hybrid.',
    'budgets':protocol.to_dict()['budgets'],'scoring':'terminated and not truncated and raw_reward == 1.0',
    'primary_contrasts':['H2-H1','H3-H2'],'secondary_contrast':'H1-H0',
    'analysis':{'unit':'task-reset pair','test':'exact two-sided discordant-pair binomial',
        'primary_multiplicity':'Holm across two contrasts; alpha 0.05','bootstrap':'paired within fixed families',
        'bootstrap_samples':10000,'analysis_seed':20250831,'limitation':'One reset per family; development only, intervals can be degenerate.'},
    'exclusion_rule':'Existing exact normalized goal, canonical task ID, or word-trigram Jaccard >=0.8 against bound prepared training memory; exclude whole H0-H3 block without replacement.',
    'executable_action_selection':False,'trained_predictions_unmodified':True,
    'memory_manifest_sha256':config['store_manifest_sha256'],'memory_material_sha256':config['memory_material_sha256'],
    'launch_ready':False,'pending':'H adapters, continuation, prompts and tested source/profile freeze are not implemented.',
    'task_notes':{'enter-text-2':'Text entry requires case transformation stated in the user goal; the model must derive the value, never a hard-coded executor transformation.',
        'click-tab-2':'Tab exploration followed by a link click; only currently visible controls may be provided.'}}
write_json(OUT/'candidate-scope.json',candidate)
(OUT/'candidate-scope.json').chmod(0o444)
os.environ.update(PYTHONPATH=str(ROOT/'src'),PLAYWRIGHT_BROWSERS_PATH=config['browser_binaries'],
    MINIWOB_URL=(Path(config['miniwob_source'])/'miniwob/html/miniwob').as_uri()+'/',
    HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
training_items=[json.loads(l) for l in Path(config['memory_material']).read_text().splitlines()]
eligible=[];checks=[]
for block in blocks:
    observations=[];goals=[]
    for repeat in range(2):
        folder=OUT/'reset-probes'/block['task']/str(repeat)
        adapter=MiniWoBAdapter(folder,browser_python=config['browser_python'])
        try:
            goals.append(adapter.rpc('reset',seed=block['stage_reset_seed'],task=block['task'])['goal'])
            view=adapter.rpc('observe',name='initial.png');write_json(folder/'initial.json',view)
            observations.append(view)
        finally: adapter.close()
        assert json.loads((folder/'browser-outcomes.json').read_text())==[], 'unexpected browser action'
    assert goals[0]==goals[1], 'reset goal changed'
    assert observations[0]['screenshot_sha256']==observations[1]['screenshot_sha256'], 'reset screenshot changed'
    assert observations[0]['control_snapshot']==observations[1]['control_snapshot'],'reset controls changed'
    task=TaskSpecification(task_id='miniwob.'+block['task'],goal=goals[0],benchmark_id='miniwob',
        benchmark_version='0.14.3',start_state_id='seeded-reset',development_partition=True)
    overlap=MiniWoBOverlapAudit(task,training_items)
    excluded=bool(overlap.record['matching_source_tasks'])
    row={**block,'task_specification':task.to_dict(),'overlap_audit':overlap.record,
        'eligibility':'EXCLUDED_TRAIN_OVERLAP' if excluded else 'ELIGIBLE',
        'initial_screenshot_sha256':observations[0]['screenshot_sha256'],'reset_replay_pass':True}
    checks.append(row)
    if not excluded:eligible.append(block['task'])
    write_json(OUT/'task-bindings.json',checks)
    print(block['task'],row['eligibility'],'deterministic reset PASS',flush=True)
scope={**candidate,'candidate_scope_sha256':sha(OUT/'candidate-scope.json'),
    'eligibility_checked_at':now(),'blocks':checks,'eligible_episodes':len(eligible)*4,
    'eligible_families':eligible,'reset_probes':12,'executor_actions':0,'model_calls':0}
write_json(OUT/'development-scope.json',scope)
(OUT/'development-scope.sha256').write_text(sha(OUT/'development-scope.json')+'\n')
for p in ['development-scope.json','development-scope.sha256']:(OUT/p).chmod(0o444)
write_json(OUT/'jobs-after.json',jobs())
assert all(sha(path)==h for path,h in bindings.items()),'asset changed during preflight'
base=json.loads((OUT/'baseline-manifest.json').read_text())
assert all(sha(ROOT/path)==h for path,h in base['files'].items()),'workspace changed during preflight'
write_json(OUT/'completion.json',{'status':'PASS','task':1,'finished_at':now(),
    'protected_workspace_files':len(base['files']),'verified_asset_bindings':len(bindings),
    'families':len(blocks),'eligible_episodes':len(eligible)*4,'reset_probes':12,
    'model_calls':0,'executor_actions':0,'memory_writes':0,'new_final_evaluation':False,
    'next_task':2,'implementation_started':False})
print('TASK 1 COMPLETE',flush=True)
