from pathlib import Path
import json,hashlib,subprocess
import torch
from PIL import Image
from web_agent.data.gold_dataset import GoldDataset
from web_agent.models.encoders.vlm_contract import get_vlm_contract
from web_agent.eval.table2.pc01_artifacts import load_pinned_local_processor
from web_agent.runtime.qwen2vl_pc01 import _RuntimeBatchBuilder,_context_text,_domain
from web_agent.runtime.contracts import PolicyObservation,RuntimeTaskView
from web_agent.labels import ACTION_TYPE,ACTION_TYPE_INV
root=Path('/home/aiub/kiyas/table2-inputs');e=root/'pc01-epoch6-seed42-full-v3'
config=json.loads((e/'resolved_config.json').read_text());manifest=json.loads((e/'pc01_export_manifest.json').read_text())
loaded=load_pinned_local_processor(config,root/'Qwen2-VL-2B-Instruct/snapshots/895c3a49bc3fa70a340399125c650a463535e71c',training_action_value_evidence_sha256=manifest['training_action_value_evidence_sha256'])
# No dataset construction or split-file loading: exercise only the pure input methods.
d=GoldDataset.__new__(GoldDataset);d.cfg=config;d.processor=loaded.processor;d.vlm_contract=get_vlm_contract(config)
runtime=_RuntimeBatchBuilder(processor=loaded.processor,config=config,torch=torch)
p=Path(__file__).parent;source=p/'small-set-20260909T093153Z';checks=[]
for task in json.loads((source/'plan.json').read_text())['tasks']:
 o=PolicyObservation(**json.loads((source/task/'request-1.json').read_text()));t=RuntimeTaskView(task_id=o.task_id,goal=o.goal)
 inp={'task_description':o.goal,'website_domain':_domain(o)}
 image=Image.open(o.screenshot_path).convert('RGB')
 train=d._vlm_inputs(inp,[image],'pre');run=runtime.stream(task=t,observations=(o,),phase='pre')
 equal={}
 for key in d.vlm_contract.model_input_keys:
  if key in train or key in run:
   a=train[key];b=run[key]
   if key in d.vlm_contract.sequence_input_keys:a=a.unsqueeze(0)
   equal[key]={'equal':bool(torch.equal(a,b)),'shape':list(b.shape),'dtype':str(b.dtype)}
 equal['image_counts']={'equal':bool(torch.equal(train['image_count'],run['image_counts']))}
 checks.append({'task':task,'image_size':list(image.size),'domain':_domain(o),'prompt_equal':d._context_text(inp,'pre')==_context_text(phase='pre',task=t,domain=_domain(o)),'tensors':equal})
sources=[]
for item in json.loads((e/'training_source_manifest.json').read_text())['files']:
 path=Path(item['path']);actual=hashlib.sha256(path.read_bytes()).hexdigest();sources.append({'path':str(path),'matches_export':actual==item['sha256']})
# Verify label source against training commit if it exists locally; never read datasets.
git=subprocess.run(['git','show','2fadf0f508cec42ce6f89b8961db7cfd2adef1df:src/web_agent/labels.py'],capture_output=True)
label={'available':git.returncode==0}
if git.returncode==0:label['byte_identical']=git.stdout==Path('src/web_agent/labels.py').read_bytes()
r={'scope':'SAVED_MINIWOB_INPUT_ALIGNMENT_ONLY','action_labels':ACTION_TYPE,'label_roundtrip':all(ACTION_TYPE_INV[v]==k for k,v in ACTION_TYPE.items()),'historical_labels':label,'source_checks':sources,'inputs':checks,'dataset_rows_read':0,'model_settings_changed':False,'paper_table_status':'N/R'}
r['tensor_prompt_parity_pass']=all(c['prompt_equal'] and all(x['equal'] for x in c['tensors'].values()) for c in checks)
(p/'input-alignment.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
