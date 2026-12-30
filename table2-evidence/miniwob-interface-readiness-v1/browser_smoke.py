"""Browser infrastructure smoke, with scripted actions; not model evaluation."""
from pathlib import Path
from types import SimpleNamespace
import json
from playwright.sync_api import sync_playwright
from web_agent.benchmarks.miniwob_support import (
    MINIWOB_CONTROL_SNAPSHOT_JAVASCRIPT, clean_miniwob_control,
    raw_reward_outcome, full_completion,
)
from web_agent.benchmarks.browsergym_webarena import _CONTROL_SNAPSHOT_JAVASCRIPT, _action_code
from web_agent.runtime.contracts import ConcreteAction, ActionType

out=Path(__file__).parent
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True)
    page=browser.new_page(viewport={'width':332,'height':214})
    page.set_content('''<button><span>Native</span></button><input>
      <span style="cursor:pointer;text-decoration:underline" onclick="window.clicked=true">Details</span>
      <span>Ordinary text</span><span style="display:none;cursor:pointer">Hidden</span>
      <script>window.clicked=false;window.WOB_RAW_REWARD_GLOBAL=12345;</script>''')
    old=page.evaluate(_CONTROL_SNAPSHOT_JAVASCRIPT)
    new=page.evaluate(MINIWOB_CONTROL_SNAPSHOT_JAVASCRIPT)
    assert len(old['controls'])==2 and len(new['controls'])==3
    assert 'WOB_RAW_REWARD_GLOBAL' not in MINIWOB_CONTROL_SNAPSHOT_JAVASCRIPT
    assert '12345' not in json.dumps(new)
    controls=[clean_miniwob_control(c) for c in new['controls']]
    custom=next(c for c in controls if c['text']=='Details')
    assert custom['tag']=='span' and custom['clickable'] and custom['link_like']
    # Model-side name resolution has separate unit coverage in the existing
    # model environment. This process exercises browser discovery/execution.
    parsed={'bbox':custom['target_bbox']}
    x,y,w,h=parsed['bbox']
    action=ConcreteAction(action_id='smoke-click',source_decision_id='scripted-fixture',
        action_type=ActionType.CLICK,bbox=tuple(parsed['bbox']),
        parameters={'target_x':x+w/2,'target_y':y+h/2,'target_bbox':parsed['bbox'],
                    'button':'left','click_count':1})
    exec(_action_code(action),{'page':page})
    assert page.evaluate('window.clicked') is True
    browser.close()

import gymnasium as gym
import browsergym.miniwob
env=gym.make('browsergym/miniwob.click-test',headless=True,action_mapping=lambda a:a)
try:
    env.reset(seed=42)
    obs,reward,term,trunc,info=env.step("page.get_by_text('Click Me!', exact=True).click()")
    outcome=raw_reward_outcome(reward=reward,terminated=term,truncated=trunc,info=info)
    assert full_completion([outcome]) and outcome['raw_reward']==1
finally:
    env.close()
report={'status':'PASS','scope':'SCRIPTED_BROWSER_INFRASTRUCTURE_SMOKE_NOT_MODEL_EVALUATION',
        'native_controls':2,'new_visible_controls':3,'custom_link_executed':True,
        'hidden_and_plain_text_excluded':True,'raw_reward_from_browsergym_info':outcome,
        'oracle_data_in_control_snapshot':False}
(out/'browser-smoke.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
