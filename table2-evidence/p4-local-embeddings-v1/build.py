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
import numpy as np,time,hashlib
from PIL import Image
from web_agent.data.gold_dataset import GoldDataset
from web_agent.models.encoders.vlm_contract import get_vlm_contract
out=Path(__file__).parent
inputs=Path('/home/aiub/kiyas/table2-evidence/p4-local-label-memory-v1')
manifest=json.loads((inputs/'manifest.json').read_text())
assert hashlib.sha256((inputs/'memory-items.jsonl').read_bytes()).hexdigest()==manifest['memory_items_sha256']
items=sorted([json.loads(l) for l in (inputs/'memory-items.jsonl').read_text().splitlines()],key=lambda x:x['memory_id'])
assert len(items)==1974
sources={};roots={}
for role,path in manifest['source_paths'].items():
 path=Path(path);assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['source_sha256'][role]
 sources[role]={r['meta']['sample_id']:r for r in json.loads(path.read_text())}
 roots[role]=path.parent if role=='original_gold' else path.parent.parent
model,processor,torch,config,contract=_load_selected_model(selection=selection,artifacts=a)
dataset=GoldDataset.__new__(GoldDataset);dataset.cfg=config;dataset.processor=processor;dataset.vlm_contract=get_vlm_contract(config)
started=time.monotonic();index=[]
for n,item in enumerate(items):
 material=item['material'];role=material['source_dataset_role'];record=sources[role][material['source_sample_id']]
 inp=record['inputs'];paths=[roots[role]/inp[k] for k in ['state_before','state_after']]
 dest=out/f'vector-{n:04d}.npy'
 identity={'memory_id':item['memory_id'],'source_task':material['canonical_task_id'],'failure_type':material['failure_type'],'strategy':material['recovery_strategy'],'embedding_image_paths':[str(p) for p in paths],'embedding_image_sha256':[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]}
 if not dest.exists():
  images=[]
  for path in paths:
   with Image.open(path) as image:images.append(image.convert('RGB').copy())
  encoded=dataset._vlm_inputs(inp,images,'post',executed_action=record['labels']['action_type'],action_value='')
  batch={}
  for key,value in encoded.items():
   if key=='image_count':batch['post_image_counts']=value
   else:batch['post_'+key]=value.unsqueeze(0) if key in dataset.vlm_contract.sequence_input_keys else value
  with torch.inference_mode():vector=model.memory_embedding(batch)[0].float().cpu().numpy()
  assert vector.shape==(768,) and np.isfinite(vector).all() and np.linalg.norm(vector)>0
  vector=vector/np.linalg.norm(vector)
  np.save(dest,vector.astype(np.float32))
 index.append(identity)
 if n%25==0 or n==len(items)-1:
  progress={'completed':n+1,'total':len(items),'elapsed_seconds':time.monotonic()-started};(out/'progress.json').write_text(json.dumps(progress));print(progress,flush=True)
vectors=np.stack([np.load(out/f'vector-{n:04d}.npy') for n in range(len(items))]);np.save(out/'embeddings.npy',vectors)
(out/'index.json').write_text(json.dumps(index,indent=2)+'\n')
# Calibrate solely on training examples, excluding each query's source task.
sim=vectors@vectors.T;tasks=np.array([i['source_task'] for i in index]);scores=[];labels=[]
for i in range(len(items)):
 allowed=np.flatnonzero(tasks!=tasks[i]);order=allowed[np.argsort(-sim[i,allowed],kind='stable')];j=int(order[0]);scores.append(float(sim[i,j]));labels.append(index[i]['strategy']==index[j]['strategy'] and index[i]['failure_type']==index[j]['failure_type'])
scores=np.array(scores);labels=np.array(labels);best=None
for threshold in sorted(set(scores.tolist()+[1.0]),reverse=True):
 predicted=scores>=threshold;tp=int((predicted&labels).sum());fp=int((predicted&~labels).sum());fn=int((~predicted&labels).sum());f1=2*tp/max(2*tp+fp+fn,1)
 if best is None or f1>best['f1']:best={'threshold':threshold,'f1':f1,'true_positive':tp,'false_positive':fp,'false_negative':fn}
(out/'calibration.json').write_text(json.dumps({'method':json.loads((out/'plan.json').read_text())['calibration'],'samples':len(items),'proxy_positive_count':int(labels.sum()),'selected':best},indent=2)+'\n')
np.savez(out/'calibration-pairs.npz',scores=scores,labels=labels)
final={'status':'EMBEDDINGS_AND_TRAIN_ONLY_CALIBRATION_COMPLETE','count':len(items),'dimension':768,'checkpoint_sha256':m['checkpoint_sha256'],'memory_input_sha256':manifest['memory_items_sha256'],'admission_threshold':best['threshold'],'evidence_basis':'training labels; calibration relevance is a label-agreement proxy, not independently judged usefulness','files':{name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ['plan.json','build.py','embeddings.npy','index.json','calibration.json','calibration-pairs.npz']}}
(out/'manifest.json').write_text(json.dumps(final,indent=2)+'\n')
for name in list(final['files'])+['manifest.json']:(out/name).chmod(0o444)
print(final,flush=True)
