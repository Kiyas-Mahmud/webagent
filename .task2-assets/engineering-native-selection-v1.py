"""Native first-action selection, no model inference/browser episodes."""
import os
os.environ['ANONYMIZED_TELEMETRY']='false'
os.environ['BROWSER_USE_CONFIG_DIR']=os.path.abspath('.task2-assets/browser-use-config')
import asyncio,json
from pathlib import Path
from browser_use import Agent
from browser_use.llm.messages import UserMessage
from web_agent.eval.task2.native_model import LocalInternVL
from web_agent.eval.task2.live import Budget
from web_agent.eval.task1.core import write_new,file_hash
class Worker:
 def call(self,op,request):
  return {'raw_response':json.dumps({'evaluation_previous_goal':'Engineering fixture','memory':'fixture','next_goal':'Enter exact text','action':[{'input':{'index':1,'text':' Exact 42! '}},{'click':{'index':2}}]}),'limit_hit':False}
async def check():
 root=Path('.task2-assets/engineering-native-selection-v1');root.mkdir(exist_ok=False)
 actor=LocalInternVL(Worker(),root,Budget())
 agent=Agent(task='Engineering fixture',llm=actor,use_thinking=False,use_judge=False,enable_signal_handler=False,
     max_actions_per_step=1,file_system_path=str(root/'agent-files'),calculate_cost=False)
 output=await agent.get_model_output([UserMessage(content='Engineering fixture')])
 actual=output.model_dump(mode='json',exclude_none=True)['action']
 saved=json.loads((root/'actor-0001-parsed.json').read_text())['native_proposal']['action']
 assert len(saved)==2 and actual==saved[:1]
 assert actual[0]['input']['text']==' Exact 42! '
 write_new(root/'result.json',{'status':'PASS','scope':'Actual native get_model_output with stub generation; zero browser episodes/GPU calls','checks':['complete two-action proposal preserved','native max_actions_per_step selects first','exact TYPE value retained'],'proposed':saved,'selected':actual,'script_sha256':file_hash(__file__)})
 print('PASS actual native first-action selection; complete proposal preserved')
asyncio.run(check())
