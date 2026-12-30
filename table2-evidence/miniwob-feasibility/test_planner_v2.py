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

from web_agent.runtime.qwen2vl_pc01 import parse_e0_action_output
p=Path(__file__).parent
source=p/'planned-recovery-20260909T095159Z/E2/runtime/transitions.jsonl'
event=json.loads(source.read_text().splitlines()[0])
observation=PolicyObservation.from_dict(event['payload']['input']['post_observation'])
task=RuntimeTaskView(task_id=observation.task_id,goal=observation.goal)
runtime=bundle.e0.action_predictor.__self__
prompt=(p/'recovery-planner-v2/prompt.txt').read_text()
assert hashlib.sha256(prompt.encode()).hexdigest()==json.loads((p/'recovery-planner-v2/manifest.json').read_text())['prompt_sha256']
raw=runtime._generate(prompt=prompt,task=task,observation=observation,suffix='')
out=p/'recovery-planner-v2/saved-input-test';out.mkdir(exist_ok=False)
(out/'response.txt').write_text(raw);(out/'response.txt').chmod(0o444)
result={'scope':'SAVED_CAUSAL_INPUT_RAW_PLANNER_DIAGNOSTIC','source':str(source),'screenshot_sha256':observation.screenshot_sha256,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'raw_response_sha256':hashlib.sha256(raw.encode()).hexdigest(),'decoding':dict(REGISTERED_GENERATION_KWARGS),'browser_action_executed':False,'paper_table_status':'N/R'}
try:
 result['parsed']=parse_e0_action_output(raw);result['status']='PARSED'
except Exception as exc:
 result.update(status='REJECTED',error_type=type(exc).__name__,error=str(exc))
try:
 value=json.loads(raw)
 if isinstance(value,dict):
  expected={'action_type','target','bbox','value'}
  result.update(actual_keys=sorted(value),missing_keys=sorted(expected-set(value)),extra_keys=sorted(set(value)-expected))
except ValueError:pass
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print('RAW RESPONSE:',repr(raw),flush=True);print(json.dumps(result,indent=2),flush=True)
