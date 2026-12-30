from pathlib import Path
import sys,inspect,hashlib,json,traceback
import web_agent.eval.table2.pc01_checkpoint_compatibility as gate
out=Path(__file__).parent
snapshots=[]
rows={}
source,start=inspect.getsourcelines(gate._state_mapping_identity)
line=start+next(i for i,s in enumerate(source) if 'encoded = canonical_json_bytes(metadata)' in s)
def local_trace(frame,event,arg):
    if event=='line' and frame.f_lineno==line:
        data=frame.f_locals
        rows[data['key']]={**data['metadata'],'sha256':hashlib.sha256(data['raw']).hexdigest()}
    elif event=='return':
        snapshots.append({'identity':arg,'tensors':dict(rows)})
        rows.clear()
        print('Captured selected model state',len(snapshots),arg,flush=True)
    return local_trace
def trace(frame,event,arg):
    if event=='call' and frame.f_code is gate._state_mapping_identity.__code__ and frame.f_back.f_code is gate.run_pc01_checkpoint_compatibility.__code__:
        return local_trace
    return None
root=Path('/home/aiub/kiyas/table2-inputs')
run=Path('/home/aiub/kiyas/webagent_comparison/outputs/model_comparison/qwen2vl_2b_gold_v2_8_dgx/seed_42')
result={'scope':'STATE_MUTATION_DIAGNOSTIC_ONLY','source_commit':'8879dbb5095da224ee972a024fe866333f6494d6','paper_table_status':'N/R','instrumentation':'Read-only Python tracing of the existing state hash metadata/raw bytes; no tensor/model/check replacement.'}
sys.settrace(trace)
try:
    gate.run_pc01_checkpoint_compatibility(export_dir=root/'pc01-epoch6-seed42-full-v3',checkpoint_path=run/'full/checkpoints/Y_QWEN2VL_2B_GOLD_V2_8_DGX_FULL_SEED42/best_e6_outcome-mcc0.624.ckpt',base_snapshot_path=root/'Qwen2-VL-2B-Instruct/snapshots/895c3a49bc3fa70a340399125c650a463535e71c',report_path=run/'full/report.json',run_contract_path=run/'run_contract.json',repository_root=Path('/home/aiub/kiyas/webagent'),expected_source_commit=result['source_commit'],output_path=out/'instrumented-gate-receipt.json')
    result['status']='PASS'
except Exception as exc:
    result.update(status='FAIL',error=str(exc),traceback=traceback.format_exc())
    tb=exc.__traceback__
    while tb:
        if tb.tb_frame.f_code is gate.run_pc01_checkpoint_compatibility.__code__:
            for key in ['restore','selected_load','e0_load','inference']:
                if key in tb.tb_frame.f_locals:result[key]=tb.tb_frame.f_locals[key]
        tb=tb.tb_next
finally:
    sys.settrace(None)
    result['snapshots']=snapshots
    if len(snapshots)==2:
        before,after=[s['tensors'] for s in snapshots]
        result['changed']={k:{'before':before.get(k),'after':after.get(k)} for k in sorted(set(before)|set(after)) if before.get(k)!=after.get(k)}
        result['unchanged_count']=sum(before.get(k)==after.get(k) for k in set(before)|set(after))
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k in ['status','error','changed','unchanged_count']},indent=2),flush=True)
