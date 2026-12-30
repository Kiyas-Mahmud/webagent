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
for line in sys.stdin:
 job=json.loads(line)
 try:
  request=json.loads(Path(job['request']).read_text())
  observation=PolicyObservation(**request)
  task=RuntimeTaskView(task_id=observation.task_id,goal=observation.goal)
  decision=bundle.selected.action_predictor(task,observation,random.Random(42))
  r={'checkpoint_sha256':m['checkpoint_sha256'],'decision':decision.to_dict()}
  try:
   parameters=provider.resolve(task,observation,decision,rng=random.Random(42))
   action=concretize(action_id='miniwob-attempt-1',decision=decision,parameters=parameters)
   r.update(status='RESOLVED',parameters=parameters.to_dict(),concrete_action=action.to_dict(),action_code=_action_code(action))
  except HybridParameterResolutionError as exc:
   r.update(status='REJECTED',reason=str(exc),resolution_trace=exc.trace.to_dict())
 except Exception as exc:
  r={'status':'ERROR','error':str(exc),'traceback':traceback.format_exc()}
 Path(job['output']).write_text(json.dumps(r,indent=2)+'\n')
