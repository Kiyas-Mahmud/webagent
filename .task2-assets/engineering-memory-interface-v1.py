"""Engineering-only LocalInternVL memory branch, no model inference/browser episodes."""
import os
os.environ['ANONYMIZED_TELEMETRY']='false'
os.environ['BROWSER_USE_CONFIG_DIR']=os.path.abspath('.task2-assets/browser-use-config')
import asyncio,json
from pathlib import Path
from pydantic import BaseModel
from browser_use.llm.messages import UserMessage
from web_agent.eval.task2.native_model import LocalInternVL
from web_agent.eval.task2.live import Budget
from web_agent.eval.task1.core import write_new,file_hash
class Output(BaseModel):action:list[dict]
class Worker:
 def __init__(self):self.requests=[]
 def call(self,op,request):
  self.requests.append(request)
  return {'raw_response':'{"action":[{"click":{"index":2}}]}','limit_hit':False,'token_count':1,'generated_tokens':[1]}
async def check():
 root=Path('.task2-assets/engineering-memory-interface-v1');root.mkdir(exist_ok=False)
 items=Path('/home/aiub/kiyas/table2-evidence/p4-local-label-memory-v1/memory-items.jsonl')
 # Raw authorized existing material is used only to exercise transport, not retrieval efficacy.
 item=json.loads(items.read_text().splitlines()[0])
 for variant in ('empty','admitted'):
  out=root/variant;out.mkdir();worker=Worker();budget=Budget();actor=LocalInternVL(worker,out,budget)
  actor.advice={'engineering_fixture':True}
  actor.memory_context=[] if variant=='empty' else [item]
  result=await actor.ainvoke([UserMessage(content='Engineering fixture')],Output)
  assert result.completion.action==[{'click':{'index':2}}]
  assert len(worker.requests)==(1 if variant=='empty' else 2)
  assert budget.calls==({'actor':1} if variant=='empty' else {'actor':1,'memory_actor':1})
  assert 'retrieved_training_examples' not in worker.requests[0]['advice']
  if variant=='admitted':assert worker.requests[1]['advice']['retrieved_training_examples']==[item]
  assert (out/'actor-0001-raw.json').exists()
 write_new(root/'result.json',{'status':'PASS','scope':'Engineering stub generation only; actual native completion type; zero GPU calls and browser episodes','checks':['empty context unchanged','B shadow preserved','admitted context delivered','both calls charged'], 'script_sha256':file_hash(__file__), 'sources':{str(p):file_hash(p) for p in [Path('src/web_agent/eval/task2/native_model.py'),Path('src/web_agent/eval/task2/model_worker.py')]}})
 print('PASS empty/admitted memory interface engineering')
asyncio.run(check())
