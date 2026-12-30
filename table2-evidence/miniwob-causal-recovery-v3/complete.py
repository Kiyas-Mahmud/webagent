from pathlib import Path
import json,hashlib
p=Path(__file__).parent;plan=json.loads((p/'plan.json').read_text());snap=p/'source-snapshot';snap.mkdir(exist_ok=False);paths={}
for path,h in plan['source_sha256'].items():
 f=Path(path);raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==h,path
 dest=snap/(h+f.suffix)
 if not dest.exists():dest.write_bytes(raw)
 paths[path]=dest.name
(snap/'paths.json').write_text(json.dumps(paths,indent=2)+'\n')
comparisons=[]
for task in plan['tasks']:
 for system in plan['systems']:
  relative=Path(task)/system;old=p.parent/'miniwob-causal-recovery-v2'/relative;new=p/relative
  assert (old/'observation-1.png').read_bytes()==(new/'observation-1.png').read_bytes()
  if system!='E0':
   def first(folder):
    e=next(json.loads(l) for l in (folder/'runtime/actions.jsonl').read_text().splitlines() if json.loads(l)['event_type']=='normal_action')['payload']['decision']
    return {k:e[k] for k in ['action_type','action_probabilities','bbox','confidence_before','parameter_hints']}
   assert first(old)==first(new)
  comparisons.append({'task':task,'system':system,'reset_unchanged':True,'selected_initial_output_unchanged':True if system!='E0' else None})
final=p.parent/'miniwob-revised-evaluation-v1/evaluation';files=json.loads((final/'artifact-manifest.json').read_text())['files'];assert all(hashlib.sha256((final/name).read_bytes()).hexdigest()==h for name,h in files.items())
mem=p.parent/'p4-local-embeddings-v1';manifest=json.loads((mem/'manifest.json').read_text());assert all(hashlib.sha256((mem/name).read_bytes()).hexdigest()==h for name,h in manifest['files'].items())
assert json.loads((p/'evidence-audit.json').read_text())['status']=='PASS'
assert json.loads((p/'context-audit.json').read_text())['status']=='PASS'
receipt={'status':'PASS','scope':plan['scope'],'producing_sources_verified_and_archived':len(paths),'cross_run_comparisons':comparisons,'original_evaluation_artifacts_unchanged':len(files),'memory_files_verified':len(manifest['files']),'memory_manifest_sha256':hashlib.sha256((mem/'manifest.json').read_bytes()).hexdigest(),'no_retraining':True,'no_decoding_changes':True,'recovery_inputs_changed':True,'instruction_prompt_unchanged':True,'final_paper_results_replaced':False}
(p/'completion.json').write_text(json.dumps(receipt,indent=2)+'\n');print('Completion verification PASS')
