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
from web_agent.runtime.recovery.strategies import build_recovery_target_evidence, build_point_target_evidence
from web_agent.benchmarks.base import BenchmarkAdapter,AdapterExecution
from web_agent.runtime.contracts import Observation,ObservationStage,ExecutionStatus,OpaqueTerminalSignal,TaskSpecification,SystemID,canonical_sha256
from web_agent.runtime.episode import EpisodeRunner
from web_agent.runtime.executor import Executor
from web_agent.runtime.protocol import RuntimeProtocol,switches_for,RuntimeStage
from web_agent.runtime.policy import CallablePolicyAdapter,PolicyKind,SystemPolicy
from web_agent.runtime.observation import ObservationBuilder
from web_agent.runtime.event_log import EpisodeEventLogs
from web_agent.runtime.recovery.controller import RecoveryController
from web_agent.runtime.named_target_policy import NamedTargetRuntime
from web_agent.runtime.recovery.controller import CallableRecoveryActionPlanner

def build_planner(*,base_action_predictor,provider,evidence_dir):
 prompt_root=Path('/home/aiub/kiyas/table2-evidence/miniwob-feasibility/recovery-planner-v2')
 prompt=(prompt_root/'prompt.txt').read_text()
 assert hashlib.sha256(prompt.encode()).hexdigest()==json.loads((prompt_root/'manifest.json').read_text())['prompt_sha256']
 runtime=NamedTargetRuntime(base=base_action_predictor.__self__,evidence_dir=Path(evidence_dir)/'named-recovery-outputs',action_prompt=prompt)
 def propose(task,observation,recovery_decision,failed_action,rng):
  decision=runtime.predict_action(task,observation,rng)
  parameters=provider.resolve(task,observation,decision,rng=rng)
  return concretize(action_id=recovery_decision.decision_id+':proposal',decision=decision,parameters=parameters)
 return CallableRecoveryActionPlanner(planner_id='frozen-qwen-visible-name-interface',planner_version='v2',callback=propose)

p=Path(__file__).parent;out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
# Preserve exact raw responses, without reformatting or modifying generation.
base_runtime=bundle.e0.action_predictor.__self__
base_generate=base_runtime._generate
raw_count=0
def capture_generate(**kwargs):
 global raw_count
 raw=base_generate(**kwargs);raw_count+=1
 (out/f'raw-base-{raw_count:04d}.json').write_text(json.dumps({'task_id':kwargs['task'].task_id,'observation_id':kwargs['observation'].observation_id,'prompt_sha256':hashlib.sha256(kwargs['prompt'].encode()).hexdigest(),'suffix':kwargs['suffix'],'response':raw},indent=2)+'\n')
 return raw
base_runtime._generate=capture_generate

class LiveAdapter(BenchmarkAdapter):
 benchmark_id='miniwob';benchmark_version='0.14.3'
 def __init__(self,folder):
  self.folder=folder;folder.mkdir(exist_ok=True);self.lock=threading.Lock();self.i=0;self.last=None
  self.log=(folder/'browser.log').open('w');self.proc=subprocess.Popen(['/home/aiub/kiyas/table2-envs/miniwob-feasibility/bin/python',str(p/'miniwob_campaign_browser.py'),str(folder)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True)
 def rpc(self,op,**kw):
  with self.lock:
   self.proc.stdin.write(json.dumps(dict(op=op,**kw))+'\n');self.proc.stdin.flush();line=self.proc.stdout.readline()
   if not line:raise RuntimeError('Browser worker exited')
   r=json.loads(line)
   if not r['ok']:raise RuntimeError(r['error'])
   return r['value']
 def reset(self,task,*,episode_id,seed):
  self.task=task;self.eid=episode_id;goal=self.rpc('reset',seed=seed,task=task.task_id.removeprefix('miniwob.'))['goal']
  if goal!=task.goal:raise ValueError('Reset goal differs from frozen task')
  return self.observe(stage=ObservationStage.RESET)
 def observe(self,*,stage,prior_action_id=None):
  self.i+=1;r=self.rpc('observe',name=f'observation-{self.i}.png',control_script=_CONTROL_SNAPSHOT_JAVASCRIPT);self.last=r['screenshot_sha256']
  snap=r.pop('control_snapshot');controls=[_clean_control_snapshot(c) for c in snap['controls']]
  oid=f'{self.eid}:obs:{self.i}'
  state={'visible_controls':controls,'observable_select_controls':[{'target_bbox':c['target_bbox'],'candidate_options':c['candidate_options']} for c in controls if c['tag']=='select'],'recovery_target_evidence':build_recovery_target_evidence(task=self.task,observation_id=oid,compatible_actions=_recovery_compatible_actions(controls))}
  state['visible_point_targets']=build_point_target_evidence(task=self.task,observation_id=oid,compatible_actions=_recovery_compatible_actions(controls))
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
from web_agent.memory.label_backed_store import LabelBackedMemoryStore
from web_agent.memory.label_runtime import LabelBackedMemoryAdapter
from web_agent.memory.miniwob_overlap import MiniWoBOverlapAudit
store=LabelBackedMemoryStore('/home/aiub/kiyas/table2-evidence/p4-local-embeddings-v1')
training_items=[json.loads(l) for l in Path('/home/aiub/kiyas/table2-evidence/p4-local-label-memory-v1/memory-items.jsonl').read_text().splitlines()]
plan=json.loads((out/'plan.json').read_text())
# Separate diagnostic before the campaign; no evaluation outcomes enter inputs.
# Duplicate the saved pre stream into post only to exercise full model.forward;
# causal action output must depend on pre alone. No dataset rows are loaded.
from web_agent.labels import ACTION_TYPE_INV
from web_agent.runtime.qwen2vl_pc01 import _bounded_bbox
selected_runtime=bundle.selected.action_predictor.__self__
parity=[]
saved=p/'small-set-20260909T093153Z'
for name in ['click-button','enter-text']:
 observation=PolicyObservation(**json.loads((saved/name/'request-1.json').read_text()))
 task_view=RuntimeTaskView(task_id=observation.task_id,goal=observation.goal)
 actual=selected_runtime.predict_action(task_view,observation,random.Random(42))
 stream=selected_runtime.batch.stream(task=task_view,observations=(observation,),phase='pre')
 inputs={**selected_runtime.batch.prefix(stream,'pre_'),**selected_runtime.batch.prefix(stream,'post_')}
 with selected_runtime.lock,selected_runtime.torch.inference_mode():
  reference=selected_runtime.model(inputs)
  probabilities=selected_runtime.torch.softmax(reference['action_type'].float(),dim=-1)[0].cpu().tolist()
 expected=[actual.action_probabilities[ACTION_TYPE_INV[i]] for i in range(6)]
 delta=max(abs(x-y) for x,y in zip(probabilities,expected))
 bbox=_bounded_bbox(reference['bbox'][0].detach().float().cpu().tolist())
 item={'task':name,'scope':'SAVED_PRE_INPUT_FORWARD_PARITY_ONLY',
       'runtime_action':actual.action_type.value,'forward_action':ACTION_TYPE_INV[max(range(6),key=probabilities.__getitem__)],
       'runtime_probabilities':expected,'forward_probabilities':probabilities,
       'max_probability_difference':delta,'bbox_equal':list(bbox)==list(actual.bbox),
       'screenshot_sha256':observation.screenshot_sha256}
 item['pass']=delta<=1e-6 and item['runtime_action']==item['forward_action'] and item['bbox_equal']
 parity.append(item)
 (out/'e1-forward-parity.json').write_text(json.dumps(parity,indent=2)+'\n')
 assert item['pass'],item
print('E1 full-forward parity PASS',flush=True)
all_results=[]
for task_name in plan['tasks']:
 task_root=out/task_name;task_root.mkdir(exist_ok=True)
 protocol=RuntimeProtocol(protocol_id='table2-miniwob-label-memory-v1',campaign_id=plan['campaign_id'],benchmark_id='miniwob',benchmark_version='0.14.3',provider_id=provider.provider_id,provider_version=provider.provider_version)
 (task_root/'runtime-protocol.json').write_text(json.dumps(protocol.to_dict(),indent=2)+'\n')
 f=protocol.rng_factory();task_id='miniwob.'+task_name
 seed=f.seed_for_key(f.key(task_id=task_id,repeat_id=0,matched_seed=42,stage=RuntimeStage.RESET,decision_index=0))
 probe=LiveAdapter(task_root/'goal-probe')
 try:goal=probe.rpc('reset',seed=seed,task=task_name)['goal']
 finally:probe.close()
 task=TaskSpecification(task_id=task_id,goal=goal,benchmark_id='miniwob',benchmark_version='0.14.3',start_state_id='seeded-reset')
 (task_root/'task-binding.json').write_text(json.dumps({'task':task.to_dict(),'stage_reset_seed':seed,'browser_reset_seed':seed%(2**32)},indent=2)+'\n')
 audit=MiniWoBOverlapAudit(task,training_items)
 (task_root/'overlap-audit.json').write_text(json.dumps(audit.record,indent=2)+'\n')
 if audit.record['matching_source_tasks']:
  all_results.append({'task':task_name,'status':'EXCLUDED_TRAIN_OVERLAP'});continue
 for system in [SystemID(x) for x in plan['systems']]:
  folder=task_root/system.value;adapter=LiveAdapter(folder);eid=f'{protocol.campaign_id}:{system.value}:{task.task_id}:repeat-0:seed-42'
  transitions={}
  def assess(task,transition,rng):
   result=bundle.selected.transition_predictor(task,transition,rng)
   transitions[transition.post_observation.observation_id]=transition
   return result
  selected=system is not SystemID.E0
  backend=bundle.selected if selected else bundle.e0
  action_predictor=backend.action_predictor if selected else NamedTargetRuntime(base=backend.action_predictor.__self__,evidence_dir=folder/'named-e0-outputs').predict_action
  policy=CallablePolicyAdapter(policy_id='validation-selected-web-agent' if selected else 'selected-backbone-unadapted',policy_version='v1',kind=PolicyKind.TRAINED if selected else PolicyKind.BASE,checkpoint_sha256=m['checkpoint_sha256'] if selected else None,action_predictor=action_predictor,transition_predictor=assess if selected else None,recovery_predictor=bundle.selected.recovery_predictor if selected else None)
  memory=LabelBackedMemoryAdapter(store=store,runtime=bundle.selected.action_predictor.__self__,transitions=transitions,require_strategy_applicability=True) if system is SystemID.E3 else None
  logs=EpisodeEventLogs(folder/'runtime',episode_id=eid,include_memory=system is SystemID.E3)
  runner=EpisodeRunner(protocol=protocol,system_policy=SystemPolicy(policy,switches_for(system)),provider=provider,executor=Executor(adapter,budgets=protocol.budgets),recovery_controller=RecoveryController(protocol.budgets,action_planner=build_planner(base_action_predictor=bundle.e0.action_predictor,provider=provider,evidence_dir=folder)) if system in {SystemID.E2,SystemID.E3} else None,memory_adapter=memory,duplicate_audit_registry=audit if memory else None,observation_builder=ObservationBuilder(processor_contract=backend.processor_contract),training_processor_contract=backend.processor_contract,event_logs=logs)
  try:r={'task':task_name,'system':system.value,'summary':runner.run(task,repeat_id=0,model_seed=42).to_dict()}
  except Exception as exc:r={'task':task_name,'system':system.value,'error':str(exc),'traceback':traceback.format_exc()}
  finally:adapter.close()
  outcomes=json.loads((folder/'browser-outcomes.json').read_text())
  r.update(environment_outcomes=outcomes,success=any(x['terminated'] and x['reward']>0 for x in outcomes),evidence_basis='training-label-memory; revised MiniWoB protocol')
  (folder/'result.json').write_text(json.dumps(r,indent=2)+'\n');all_results.append(r)
  (out/'progress.json').write_text(json.dumps({'completed_episodes':len(all_results),'latest':r},indent=2)+'\n');print(json.dumps(r),flush=True)
(out/'results.json').write_text(json.dumps(all_results,indent=2)+'\n')
