"""Replay the saved causal observation through the registered hybrid resolver."""
from pathlib import Path
import json,random,hashlib,traceback
# Reuse exact artifact bindings from the one-action worker, without running prediction.
p=Path(__file__).parent
exec((p/'pc01_predict.py').read_text().split("print('Loading registered PC-01 checkpoint'")[0])
from web_agent.runtime.qwen2vl_pc01 import load_pc01_runtime_backends, E0_ACTION_PROMPT, E0_PARSER_ID, E0_PARSER_VERSION, PARAMETER_PROVIDER_PROMPT, REGISTERED_GENERATION_KWARGS
from web_agent.runtime.checkpoint_inference import ValidationSelectedBackbone
from web_agent.runtime.contracts import PreActionDecision
from web_agent.runtime.action_parameters import build_registered_hybrid_parameter_provider,HybridParameterResolutionError
source=p/'pc01-action-20260909T091847Z'
request=json.loads((source/'request.json').read_text())
decision=PreActionDecision.from_dict(json.loads((source/'prediction.json').read_text())['decision'])
observation=PolicyObservation(**request)
task=RuntimeTaskView(task_id=observation.task_id,goal=observation.goal)
e0=ValidationSelectedBackbone(manifest_id='pc01-miniwob-parameter-feasibility',backbone_id='Qwen/Qwen2-VL-2B-Instruct',backbone_revision=m['model_revision'],backbone_path=base,backbone_sha256=m['base_snapshot_directory_payload_sha256'],resolved_config_sha256=m['files']['e0_resolved_config.json']['sha256'],processor_contract_sha256=m['processor_contract_sha256'],base_prompt_sha256=hashlib.sha256(E0_ACTION_PROMPT.encode()).hexdigest(),parser_id=E0_PARSER_ID,parser_version=E0_PARSER_VERSION,validation_rows_read=int(report['val_rows']))
r={'scope':'SAVED_CAUSAL_OBSERVATION_PARAMETER_FEASIBILITY_ONLY','source':str(source),'selected_action':decision.action_type.value,'browser_action_executed':False,'paper_table_status':'N/R'}
try:
 print('Loading registered frozen models for parameter resolver',flush=True)
 bundle=load_pc01_runtime_backends(selected=selection,e0=e0,artifacts=a)
 provider=build_registered_hybrid_parameter_provider(fallback_resolver=bundle.parameter_fallback_resolver,fallback_policy_id='pc01-unadapted-base-parameters',fallback_policy_version='v1',prompt_text=PARAMETER_PROVIDER_PROMPT,decoding_parameters=REGISTERED_GENERATION_KWARGS)
 try:
  parameters=provider.resolve(task,observation,decision,rng=random.Random(42))
  r.update(status='RESOLVED',parameters=parameters.to_dict())
 except HybridParameterResolutionError as exc:
  r.update(status='REJECTED',error=str(exc),trace=exc.trace.to_dict())
except Exception as exc:
 r.update(status='ERROR',error=str(exc),traceback=traceback.format_exc())
(p/'parameter-result.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2),flush=True)
