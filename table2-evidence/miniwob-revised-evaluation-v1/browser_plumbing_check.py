"""Separate browser-only plumbing test, never included in model results."""
from pathlib import Path
import subprocess,os,json
root=Path(__file__).parent/'browser-plumbing';root.mkdir(exist_ok=False)
env=dict(os.environ,MINIWOB_URL='file:///home/aiub/kiyas/table2-inputs/miniwob-plusplus/miniwob/html/miniwob/',PLAYWRIGHT_BROWSERS_PATH='/home/aiub/kiyas/table2-inputs/miniwob-browsers')
with (root/'browser.log').open('w') as log:
 p=subprocess.Popen(['/home/aiub/kiyas/table2-envs/miniwob-feasibility/bin/python','/home/aiub/kiyas/table2-evidence/miniwob-feasibility/miniwob_campaign_browser.py',str(root)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,env=env)
 def rpc(op,**kw):
  p.stdin.write(json.dumps(dict(op=op,**kw))+'\n');p.stdin.flush();r=json.loads(p.stdout.readline());assert r['ok'],r;return r['value']
 try:
  goal=rpc('reset',task='click-test',seed=42)
  before=rpc('observe',name='before.png')
  executed=rpc('execute',code="page.locator('button').first.click()")
  after=rpc('observe',name='after.png');terminal=rpc('terminal');rpc('close')
 finally:p.stdin.close();p.wait(timeout=20)
 outcomes=json.loads((root/'browser-outcomes.json').read_text());assert not executed['action_error'];assert len(outcomes)==1 and outcomes[0]['terminated'] and outcomes[0]['reward']>0
 (root/'result.json').write_text(json.dumps({'status':'PASS','scope':'BROWSER_ONLY_ENGINEERING_CHECK_NOT_MODEL_EVALUATION','action':'click first visible button on click-test','goal':goal,'before':before,'after':after,'terminal':terminal,'outcomes':outcomes},indent=2)+'\n');print('Browser execution + positive terminal reward plumbing PASS; excluded from model evaluation.')
