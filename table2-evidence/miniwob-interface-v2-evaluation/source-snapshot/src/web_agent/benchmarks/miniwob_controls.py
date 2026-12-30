"""Observable MiniWoB controls. No task variables, evaluator state or answers."""
from collections.abc import Mapping
import json

CONTROL_INTERFACE = 'miniwob-observable-controls-v2'

# Only DOM presentation/interaction properties are read. Password contents are
# never exported; the actor can remember values it issued itself.
CONTROL_JAVASCRIPT = r'''() => {
  const width = Math.max(innerWidth, 1), height = Math.max(innerHeight, 1);
  const native = 'a,button,input,textarea,select,[role="button"],[contenteditable="true"]';
  const visible = e => { const r=e.getBoundingClientRect(), s=getComputedStyle(e);
    return r.width>0 && r.height>0 && r.bottom>0 && r.right>0 && r.top<height && r.left<width &&
      s.display!=='none' && s.visibility!=='hidden' && s.opacity!=='0'; };
  const text = e => String(e.innerText || e.textContent || '').trim();
  const candidates = Array.from(document.querySelectorAll(native));
  for (const e of document.querySelectorAll('[role="link"],span,div')) {
    if(e.closest(native)) continue;
    if(e.getAttribute('role')!=='link' && getComputedStyle(e).cursor!=='pointer') continue;
    if(Array.from(e.children).some(c=>visible(c) && getComputedStyle(c).cursor==='pointer')) continue;
    candidates.push(e);
  }
  const round = x=>Math.round(x*1000000)/1000000;
  return {controls: candidates.filter(visible).slice(0,512).map(e=>{
    const r=e.getBoundingClientRect(), s=getComputedStyle(e), tag=e.tagName.toLowerCase();
    const input_type=String(e.getAttribute('type')||'').toLowerCase();
    const labels=[];
    const add=(value,source)=>{value=String(value||'').trim().slice(0,240);
      if(value && !labels.some(x=>x.value===value && x.source===source)) labels.push({value,source});};
    for(const l of Array.from(e.labels||[])) if(visible(l)) add(text(l),'associated_label');
    for(const id of String(e.getAttribute('aria-labelledby')||'').split(/\s+/)) {
      const l=document.getElementById(id); if(l && visible(l)) add(text(l),'aria_labelledby');
    }
    add(e.getAttribute('aria-label'),'aria_label');
    const parent=e.parentElement;
    if(!labels.length && parent) {
      const peers=Array.from(parent.querySelectorAll('input,textarea,select,[contenteditable="true"]')).filter(visible);
      const ls=Array.from(parent.children).filter(l=>l.tagName==='LABEL' && visible(l));
      if(peers.length===1 && peers[0]===e && ls.length===1 && !ls[0].control) add(text(ls[0]),'unique_sibling_label');
    }
    add(e.getAttribute('placeholder'),'placeholder');
    const buttonValue=tag==='input' && ['button','submit','reset'].includes(input_type);
    const displayText=['input','textarea','select'].includes(tag) ? (buttonValue?String(e.value||''):'') : text(e);
    const editable=tag==='textarea' || tag==='input' || e.isContentEditable;
    const value=editable && input_type!=='password' && !['radio','checkbox'].includes(input_type) ? String(e.value||'').slice(0,240) : null;
    const left=Math.max(0,r.left), top=Math.max(0,r.top), right=Math.min(width,r.right), bottom=Math.min(height,r.bottom);
    return {tag, input_type, role:String(e.getAttribute('role')||''),
      source_id:String(e.getAttribute('bid')||e.id||''), name:String(e.getAttribute('name')||'').slice(0,160),
      text:displayText.slice(0,240), accessible_names:labels, value,
      value_present:editable ? Boolean(e.value || e.innerText) : false,
      target_bbox:[round(left/width),round(top/height),round((right-left)/width),round((bottom-top)/height)],
      candidate_options:tag==='select'?Array.from(e.options).map(o=>o.value||text(o)).slice(0,256):[],
      destination:tag==='a'?String(e.href||''):'', clickable:true,
      link_like:tag==='a'||e.getAttribute('role')==='link'||s.textDecorationLine.includes('underline'),
      contenteditable:Boolean(e.isContentEditable), disabled:Boolean(e.disabled)||e.getAttribute('aria-disabled')==='true',
      readonly:Boolean(e.readOnly)||e.getAttribute('aria-readonly')==='true',
      checked: ['radio','checkbox'].includes(input_type)?Boolean(e.checked):null,
      selected:tag==='select'?Array.from(e.selectedOptions).map(o=>o.value||text(o)):[],
      focused:document.activeElement===e};
  })};
}'''


def supported_actions(control):
    """One capability rule shared by descriptions, resolver and executor."""
    if control.get('disabled') is True:
        return ()
    tag, kind = control.get('tag'), control.get('input_type', '')
    actions = []
    if tag in {'a','button','input','textarea','select'} or control.get('clickable') is True or control.get('role') in {'button','link'} or control.get('contenteditable') is True:
        actions.append('CLICK')
    editable = (tag == 'textarea' or control.get('contenteditable') is True or
                (tag == 'input' and kind not in {'button','checkbox','radio','submit','reset','file','image','hidden','range','color'}))
    if editable and not control.get('readonly'):
        actions.append('TYPE')
    if tag == 'select' and not control.get('readonly'):
        actions.append('SELECT')
    return tuple(actions)


def bind_controls(snapshot, observation_id):
    from urllib.parse import urlsplit
    from web_agent.runtime.contracts import _validate_bbox
    controls = []
    for i, raw in enumerate(snapshot['controls']):
        c = dict(raw)
        _validate_bbox(tuple(c['target_bbox']))
        for field in ('disabled','readonly','focused','value_present','contenteditable','clickable','link_like'):
            if type(c.get(field)) is not bool:
                raise ValueError('invalid visible control flag: '+field)
        if c['checked'] is not None and type(c['checked']) is not bool:
            raise ValueError('invalid checked flag')
        if any(set(l)!={'value','source'} or not all(isinstance(v,str) for v in l.values()) for l in c['accessible_names']):
            raise ValueError('invalid visible label')
        url=urlsplit(c['destination'])
        if url.scheme not in {'http','https'} or not url.hostname or url.username or url.password:
            c['destination']=''
        c.update(control_id=f"o{observation_id.rsplit(':',1)[-1]}:c{i}", observation_id=observation_id,
                 control_interface=CONTROL_INTERFACE, supported_actions=list(supported_actions(c)))
        controls.append(c)
    return controls


def aliases(control):
    values=[control.get('name',''),control.get('text','')]
    values.extend(x['value'] for x in control.get('accessible_names',()))
    return {' '.join(v.casefold().split()) for v in values if isinstance(v,str) and v.strip()}


def prompt_controls(observation):
    # The containing observation binds the list; don't repeat long IDs per control.
    return [{k:v for k,v in c.items() if k not in {'observation_id','source_id','control_interface'}}
            for c in observation.current_page_state.get('visible_controls',())]


def control_suffix(observation):
    if observation.current_page_state.get('control_interface') != CONTROL_INTERFACE:
        return ''
    return '\ncurrent_controls: '+json.dumps({'schema':CONTROL_INTERFACE,
        'controls':prompt_controls(observation)},sort_keys=True)


def validate_control_action(action_type, values, bbox, observation):
    """Validate the actual predicted point, without moving it or changing type."""
    if observation.current_page_state.get('control_interface') != CONTROL_INTERFACE or action_type not in {'CLICK','TYPE','SELECT'}:
        return None
    if bbox is None:
        raise ValueError('TARGET_BOX_MISSING')
    x=values.get('target_x',bbox[0]+bbox[2]/2); y=values.get('target_y',bbox[1]+bbox[3]/2)
    matches=[]
    for c in observation.current_page_state['visible_controls']:
        if c['observation_id'] != observation.observation_id:
            raise ValueError('STALE_CONTROL_OBSERVATION')
        left,top,width,height=c['target_bbox']
        if left<=x<=left+width and top<=y<=top+height:
            matches.append(c)
    if len(matches)!=1:
        raise ValueError(f'TARGET_POINT_MATCH_COUNT:{len(matches)}')
    if action_type not in supported_actions(matches[0]):
        raise ValueError(f"ACTION_TARGET_INCOMPATIBLE:{action_type}:{matches[0]['control_id']}")
    return matches[0]


def compatible_actions(controls):
    from web_agent.runtime.contracts import ActionType, ConcreteAction
    actions=[]
    for i,c in enumerate(controls):
        x,y,w,h=c['target_bbox']
        for kind in supported_actions(c):
            actions.append(ConcreteAction(action_id=f'control-{i}-{kind}',source_decision_id=CONTROL_INTERFACE,
                action_type=ActionType(kind),bbox=tuple(c['target_bbox']),
                parameters={'target_x':x+w/2,'target_y':y+h/2,'target_bbox':c['target_bbox']}))
        if c.get('destination'):
            actions.append(ConcreteAction(action_id=f'control-{i}-NAVIGATE',source_decision_id=CONTROL_INTERFACE,
                action_type=ActionType.NAVIGATE,parameters={'url':c['destination']}))
    actions.append(ConcreteAction(action_id='viewport-scroll',source_decision_id=CONTROL_INTERFACE,
        action_type=ActionType.SCROLL,parameters={'container':'viewport'}))
    return actions
