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
print('Loading registered PC-01 checkpoint',flush=True)
model,processor,torch,config,contract=_load_selected_model(selection=selection,artifacts=a)
runtime=_SelectedCheckpointRuntime(model=model,processor=processor,torch=torch,config=config,checkpoint_sha256=m['checkpoint_sha256'],processor_contract=contract)
request=json.loads(Path(sys.argv[1]).read_text())
observation=PolicyObservation(**request)
decision=runtime.predict_action(RuntimeTaskView(task_id=observation.task_id,goal=observation.goal),observation,random.Random(42))
Path(sys.argv[2]).write_text(json.dumps({'checkpoint_sha256':m['checkpoint_sha256'],'decision':decision.to_dict()},indent=2)+'\n')
print('Prediction saved',flush=True)
