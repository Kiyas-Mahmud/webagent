"""Single causal screenshot prediction using the unchanged registered runtime."""
from pathlib import Path
import json, random, sys
from web_agent.runtime.checkpoint_inference import ValidationSelectedCheckpoint
from web_agent.runtime.contracts import RuntimeTaskView, PolicyObservation
from web_agent.runtime.qwen2vl_pc01 import PC01RuntimeArtifacts, _load_selected_model, _SelectedCheckpointRuntime
root=Path('/home/aiub/kiyas/table2-inputs')
export=root/'pc01-epoch6-seed42-full-v3'
base=root/'Qwen2-VL-2B-Instruct/snapshots/895c3a49bc3fa70a340399125c650a463535e71c'
full=Path('/home/aiub/kiyas/webagent_comparison/outputs/model_comparison/qwen2vl_2b_gold_v2_8_dgx/seed_42/full')
m=json.loads((export/'pc01_export_manifest.json').read_text())
report=json.loads((full/'report.json').read_text())
selection=ValidationSelectedCheckpoint(manifest_id='pc01-miniwob-one-action-feasibility',model_seed=42,checkpoint_path=full/'checkpoints/Y_QWEN2VL_2B_GOLD_V2_8_DGX_FULL_SEED42/best_e6_outcome-mcc0.624.ckpt',selected_checkpoint_sha256=m['checkpoint_sha256'],resolved_config_sha256=m['resolved_config_payload_sha256'],processor_contract_sha256=m['processor_contract_sha256'],validation_rows_read=int(report['val_rows']))
a=PC01RuntimeArtifacts(resolved_config_path=export/'resolved_config.json',processor_contract_path=export/'processor_contract.json',processor_source=base,e0_resolved_config_path=export/'e0_resolved_config.json',e0_processor_contract_path=export/'e0_processor_contract.json',e0_backbone_path=base,export_manifest_path=export/'pc01_export_manifest.json',training_action_value_evidence_path=export/'training_action_value_evidence.json')

import hashlib
from web_agent.runtime.qwen2vl_pc01 import load_pc01_runtime_backends, E0_ACTION_PROMPT, E0_PARSER_ID, E0_PARSER_VERSION, PARAMETER_PROVIDER_PROMPT, REGISTERED_GENERATION_KWARGS
from web_agent.runtime.checkpoint_inference import ValidationSelectedBackbone
from web_agent.runtime.action_parameters import build_registered_hybrid_parameter_provider, HybridParameterResolutionError, concretize
from web_agent.benchmarks.browsergym_webarena import _action_code
e0=ValidationSelectedBackbone(manifest_id='pc01-miniwob-parameter-feasibility',backbone_id='Qwen/Qwen2-VL-2B-Instruct',backbone_revision=m['model_revision'],backbone_path=base,backbone_sha256=m['base_snapshot_directory_payload_sha256'],resolved_config_sha256=m['files']['e0_resolved_config.json']['sha256'],processor_contract_sha256=m['processor_contract_sha256'],base_prompt_sha256=hashlib.sha256(E0_ACTION_PROMPT.encode()).hexdigest(),parser_id=E0_PARSER_ID,parser_version=E0_PARSER_VERSION,validation_rows_read=int(report['val_rows']))

import traceback
bundle=load_pc01_runtime_backends(selected=selection,e0=e0,artifacts=a)
provider=build_registered_hybrid_parameter_provider(fallback_resolver=bundle.parameter_fallback_resolver,fallback_policy_id='pc01-unadapted-base-parameters',fallback_policy_version='v1',prompt_text=PARAMETER_PROVIDER_PROMPT,decoding_parameters=REGISTERED_GENERATION_KWARGS)
import subprocess,threading,datetime
from web_agent.benchmarks.browsergym_webarena import _CONTROL_SNAPSHOT_JAVASCRIPT,_clean_control_snapshot,_recovery_compatible_actions
from web_agent.runtime.recovery.strategies import build_recovery_target_evidence
from web_agent.benchmarks.base import BenchmarkAdapter,AdapterExecution
from web_agent.runtime.contracts import Observation,ObservationStage,ExecutionStatus,OpaqueTerminalSignal,TaskSpecification,SystemID,canonical_sha256
from web_agent.runtime.episode import EpisodeRunner
from web_agent.runtime.executor import Executor
from web_agent.runtime.protocol import RuntimeProtocol,switches_for,RuntimeStage
from web_agent.runtime.policy import CallablePolicyAdapter,PolicyKind,SystemPolicy
from web_agent.runtime.observation import ObservationBuilder
from web_agent.runtime.event_log import EpisodeEventLogs
from web_agent.runtime.recovery.controller import RecoveryController
from frozen_recovery_planner_v2 import build_planner
p=Path(__file__).parent;out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
class LiveAdapter(BenchmarkAdapter):
 benchmark_id='miniwob-development';benchmark_version='0.14.3'
 def __init__(self,folder):
  self.folder=folder;folder.mkdir(exist_ok=True);self.lock=threading.Lock();self.i=0;self.last=None
  self.log=(folder/'browser.log').open('w');self.proc=subprocess.Popen(['/home/aiub/kiyas/table2-envs/miniwob-feasibility/bin/python',str(p/'episode_browser_with_controls.py'),str(folder)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True)
 def rpc(self,op,**kw):
  with self.lock:
   self.proc.stdin.write(json.dumps(dict(op=op,**kw))+'\n');self.proc.stdin.flush();line=self.proc.stdout.readline()
   if not line:raise RuntimeError('Browser worker exited')
   r=json.loads(line)
   if not r['ok']:raise RuntimeError(r['error'])
   return r['value']
 def reset(self,task,*,episode_id,seed):
  self.task=task;self.eid=episode_id;goal=self.rpc('reset',seed=seed)['goal']
  if goal!=task.goal:raise ValueError('Reset goal differs from frozen task')
  return self.observe(stage=ObservationStage.RESET)
 def observe(self,*,stage,prior_action_id=None):
  self.i+=1;r=self.rpc('observe',name=f'observation-{self.i}.png',control_script=_CONTROL_SNAPSHOT_JAVASCRIPT);self.last=r['screenshot_sha256']
  snap=r.pop('control_snapshot');controls=[_clean_control_snapshot(c) for c in snap['controls']]
  oid=f'{self.eid}:obs:{self.i}'
  state={'visible_controls':controls,'observable_select_controls':[{'target_bbox':c['target_bbox'],'candidate_options':c['candidate_options']} for c in controls if c['tag']=='select'],'recovery_target_evidence':build_recovery_target_evidence(task=self.task,observation_id=oid,compatible_actions=_recovery_compatible_actions(controls))}
  r['page_state']=state
  return Observation(observation_id=f'{self.eid}:obs:{self.i}',episode_id=self.eid,stage=stage,prior_action_id=prior_action_id,**r)
 def execute(self,action):
  before=self.last;r=self.rpc('execute',code=_action_code(action));self.i+=1;after=self.rpc('observe',name=f'execution-{self.i}.png');error=r['action_error']
  return AdapterExecution(status=ExecutionStatus.ERROR if error else ExecutionStatus.EXECUTED,state_changed=before!=after['screenshot_sha256'],error_kind='BROWSER_ACTION_ERROR' if error else None,message=error)
 def terminal_signal(self,task,binding=None):
  return OpaqueTerminalSignal(event_id=f'{self.eid}:terminal:{self.i}',token_sha256=canonical_sha256({'episode':self.eid,'index':self.i,'binding':binding.record_sha256 if binding else None}),terminate=self.rpc('terminal')['terminate'])
 def close(self):
  if self.proc.poll() is None:
   try:self.rpc('close')
   finally:self.proc.stdin.close();self.proc.wait(timeout=20);self.log.close()
protocol=RuntimeProtocol(protocol_id='miniwob-recovery-diagnostic',campaign_id='matched-recovery-20260909T094759Z')
f=protocol.rng_factory();seed=f.seed_for_key(f.key(task_id='miniwob.click-button',repeat_id=0,matched_seed=42,stage=RuntimeStage.RESET,decision_index=0))
probe=LiveAdapter(out/'goal-probe')
try:goal=probe.rpc('reset',seed=seed)['goal']
finally:probe.close()
task=TaskSpecification(task_id='miniwob.click-button',goal=goal,benchmark_id='miniwob-development',benchmark_version='0.14.3',start_state_id='seeded-reset')
policy=CallablePolicyAdapter(policy_id='validation-selected-web-agent',policy_version='v1',kind=PolicyKind.TRAINED,checkpoint_sha256=m['checkpoint_sha256'],action_predictor=bundle.selected.action_predictor,transition_predictor=bundle.selected.transition_predictor,recovery_predictor=bundle.selected.recovery_predictor)
results=[]
for system in [SystemID.E1,SystemID.E2]:
 folder=out/system.value;adapter=LiveAdapter(folder);eid=f'{protocol.campaign_id}:{system.value}:{task.task_id}:repeat-0:seed-42'
 logs=EpisodeEventLogs(folder/'runtime',episode_id=eid,include_memory=False)
 runner=EpisodeRunner(protocol=protocol,system_policy=SystemPolicy(policy,switches_for(system)),provider=provider,executor=Executor(adapter,budgets=protocol.budgets),recovery_controller=RecoveryController(protocol.budgets, action_planner=build_planner(base_action_predictor=bundle.e0.action_predictor, provider=provider, evidence_dir=folder)) if system is SystemID.E2 else None,observation_builder=ObservationBuilder(processor_contract=bundle.selected.processor_contract),training_processor_contract=bundle.selected.processor_contract,event_logs=logs)
 try:r={'system':system.value,'summary':runner.run(task,repeat_id=0,model_seed=42).to_dict()}
 except Exception as exc:r={'system':system.value,'error':str(exc),'traceback':traceback.format_exc()}
 finally:adapter.close()
 results.append(r);(folder/'result.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
(out/'result.json').write_text(json.dumps({'scope':'LIVE_EPISODE_RUNNER_DIAGNOSTIC_WITH_FROZEN_BASE_PLANNER','paper_table_status':'N/R','reset_seed':seed,'task':task.to_dict(),'missing':'no E3 memory or registered campaign assurance','results':results},indent=2)+'\n')
