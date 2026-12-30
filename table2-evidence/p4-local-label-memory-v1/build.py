"""Build train-label-backed development memory without asserting independent review."""
from pathlib import Path
import hashlib,json,collections,datetime
root=Path(__file__).parent
prep=Path('/home/aiub/kiyas/table2-inputs/kaggle-p4-output-178c24a/table2-p4-prepare-only-v1/preparation')
sources={'original_gold':Path('/home/aiub/kiyas/webagent_full/data/original/final_data_set_40k/split_train.json'),'retry_abort_supplement_v2':Path('/home/aiub/kiyas/webagent_full/data/supplement/web_gold_40k_retry_abort_supplement_v2_kaggle/data/supplement_train.json')}
expected={'original_gold':'0522807d74256fa303a20d5b8f3bb1653de44aad187660a655580c708c7ae3de','retry_abort_supplement_v2':'67ade5e971e8fa2f58ec8a269b1e476ae8cc2349a89eb3e3e0d5e161c47c1098'}
datasets={}
for role,path in sources.items():
 assert hashlib.sha256(path.read_bytes()).hexdigest()==expected[role]
 datasets[role]={r['meta']['sample_id']:r for r in json.loads(path.read_text())}
manifest=json.loads((prep/'preparation_manifest.json').read_text())
queue=prep/'review_queue.jsonl';assert hashlib.sha256(queue.read_bytes()).hexdigest()==manifest['files']['review_queue.jsonl']['sha256']
items=[];excluded=[];image_hashes={}
for line in queue.read_text().splitlines():
 q=json.loads(line);role=q['source_dataset_role'];sid=q['source_sample_id'];labels=q['declared_training_labels']
 assert role in datasets and sid in datasets[role]
 assert datasets[role][sid]['labels']['recovery_success'] is True
 assert labels['recovery_success'] is True and labels['memory_update_flag'] is True
 material=q['memory_item_source_material'];causal=q['causal_material'];reason=[];images={}
 for field,hashfield in [('failure_state_reference','pre_recovery_state_sha256'),('post_recovery_state_reference','post_recovery_state_sha256')]:
  image_root=sources[role].parent if role=='original_gold' else sources[role].parent.parent
  path=image_root/causal[field]
  if not path.is_file():reason.append('missing '+field);continue
  sha=image_hashes.setdefault(str(path),hashlib.sha256(path.read_bytes()).hexdigest())
  if sha!=causal[hashfield]:reason.append('hash mismatch '+field)
  images[field]=str(path)
 if material['recovery_strategy'] in {'ABORT','NONE'}:reason.append('not an executable corrective strategy: '+material['recovery_strategy'])
 if reason:excluded.append({'queue_id':q['queue_id'],'reasons':reason});continue
 items.append({'memory_id':q['queue_id'],'evidence_basis':'training_dataset_labels','source_split':'train','independently_verified':False,'final_task_success':None,'user_accepts_existing_dataset_review':True,'recorded_source_review_status':q['source_review_status'],'material':material,'image_paths':images,'labelled_recovery_success':True,'source_dataset_sha256':expected[role]})
records=''.join(json.dumps(i,sort_keys=True,separators=(',',':'))+'\n' for i in items)
(root/'memory-items.jsonl').write_text(records)
(root/'excluded.json').write_text(json.dumps(excluded,indent=2)+'\n')
report={'schema_version':'development.train-label-memory.v1','created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'TRAIN_LABEL_BACKED_DEVELOPMENT_MEMORY_NOT_INDEPENDENT_VERIFICATION','source_paths':{k:str(v) for k,v in sources.items()},'source_sha256':expected,'candidate_count':2065,'items_with_verified_local_image_bytes':len(items),'excluded_items':len(excluded),'memory_items_sha256':hashlib.sha256(records.encode()).hexdigest(),'strategy_counts':dict(collections.Counter(i['material']['recovery_strategy'] for i in items)),'unique_images_checked':len(image_hashes),'embeddings_built':False,'registered_E3_store_ready':False,'final_task_success_inferred':False,'validation_or_test_rows_read':0,'paper_table_status':'N/R'}
(root/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
for name in ['memory-items.jsonl','excluded.json','manifest.json']:(root/name).chmod(0o444)
print(json.dumps(report,indent=2))
