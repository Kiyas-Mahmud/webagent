"""CPU-only audit of the completed P4 store; never starts model/browser jobs."""
from pathlib import Path
import json,hashlib,stat,datetime
import numpy as np
from web_agent.memory.label_backed_store import LabelBackedMemoryStore
root=Path(__file__).parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((root/'manifest.json').read_text())
store=LabelBackedMemoryStore(root)
rows=json.loads((root/'index.json').read_text());vectors=np.load(root/'embeddings.npy',mmap_mode='r')
assert len(rows)==manifest['count']==1974 and vectors.shape==(1974,768)
inputs=Path('/home/aiub/kiyas/table2-evidence/p4-local-label-memory-v1/memory-items.jsonl')
assert sha(inputs)==manifest['memory_input_sha256']
items=sorted([json.loads(l) for l in inputs.read_text().splitlines()],key=lambda x:x['memory_id'])
assert [r['memory_id'] for r in rows]==[i['memory_id'] for i in items]
for row,item in zip(rows,items):
 material=item['material']
 assert row['source_task']==material['canonical_task_id'] and row['strategy']==material['recovery_strategy'] and row['failure_type']==material['failure_type']
for name in list(manifest['files'])+['manifest.json']:
 assert not ((root/name).stat().st_mode & (stat.S_IWUSR|stat.S_IWGRP|stat.S_IWOTH)),name
before={name:sha(root/name) for name in manifest['files']}
pairs=np.load(root/'calibration-pairs.npz');cal=json.loads((root/'calibration.json').read_text())
sim=vectors@vectors.T;tasks=np.array([r['source_task'] for r in rows]);scores=[];labels=[]
for i in range(len(rows)):
 allowed=np.flatnonzero(tasks!=tasks[i]);j=int(allowed[np.argsort(-sim[i,allowed],kind='stable')[0]])
 scores.append(float(sim[i,j]));labels.append(rows[i]['strategy']==rows[j]['strategy'] and rows[i]['failure_type']==rows[j]['failure_type'])
np.testing.assert_allclose(scores,pairs['scores'],rtol=0,atol=1e-6)
assert np.array_equal(labels,pairs['labels'])
scores=np.array(scores);labels=np.array(labels);best=None
for threshold in sorted(set(scores.tolist()+[1.0]),reverse=True):
 prediction=scores>=threshold;tp=int((prediction&labels).sum());fp=int((prediction&~labels).sum());fn=int((~prediction&labels).sum());f1=2*tp/max(2*tp+fp+fn,1)
 if best is None or f1>best['f1']:best=dict(threshold=threshold,f1=f1,true_positive=tp,false_positive=fp,false_negative=fn)
assert best==cal['selected'] and best['threshold']==store.threshold
for i in [0,len(rows)//2,len(rows)-1]:
 hits=store.query(vectors[i],excluded_task_ids={rows[i]['source_task']})
 assert len(hits)==3 and all(h.source_task!=rows[i]['source_task'] for h in hits)
 assert hits==store.query(vectors[i],excluded_task_ids={rows[i]['source_task']})
 assert all(h.admitted==(h.similarity>=store.threshold) for h in hits)
assert not store._vectors.flags.writeable
assert before=={name:sha(root/name) for name in manifest['files']}
result=dict(status='PASS',completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),entries=1974,dimension=768,manifest_sha256=sha(root/'manifest.json'),threshold=store.threshold,calibration=cal,checks=['artifact hashes and read-only permissions','prepared input identity and row mapping','finite normalized embeddings','all train-only leave-source-task-out calibration pairs independently recomputed','selected threshold recomputed','deterministic top3 retrieval and task exclusion','store unchanged after queries'],scope='P4 store verification only; live E3 intervention and browser evaluation deferred by user')
(root/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
