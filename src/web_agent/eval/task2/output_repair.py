"""Repair of malformed native Browser Use answers (all configurations, 2026-12-31).

In the two live runs before v4 most rejected answers named a known action by its
schema class or put the parameter under the wrong key: {"DoneAction": {...}} for
{"done": {...}}, {"click": {"click": 453}} for {"click": {"index": 453}},
{"send_keys": "Enter"}. The intended action is unambiguous there, so it is
renamed. Nothing is guessed: an answer without an action stays invalid and the
actor is asked once more, with a short description of what was wrong.

This is interface work, not recovery: the agent alone gets it too.
"""
import json

# The one required parameter of each action that takes a single value.
MAIN_PARAMETER = {'click': 'index', 'send_keys': 'keys', 'navigate': 'url'}
ALIASES = {'doneaction': 'done', 'doneactionmodel': 'done', 'clickaction': 'click', 'clickelementaction': 'click',
           'inputtextaction': 'input', 'input_text': 'input', 'scrollaction': 'scroll', 'navigateaction': 'navigate',
           'go_to_url': 'navigate', 'sendkeysaction': 'send_keys', 'gobackaction': 'go_back',
           'selectdropdownoptionaction': 'select_dropdown'}
# Browser Use scrolls page by page: "720 pages" (meant as pixels, with "Scroll down 720px" as its
# stated goal) took 160 seconds per step. From 100 on the number is read as pixels; 10 is Browser
# Use's own value for "to the bottom".
VIEWPORT_HEIGHT, PIXELS_FROM, MAX_SCROLL_PAGES = 720, 100, 10.0


def repair_action(action):
    """(repaired action, list of repairs). Unknown shapes are returned unchanged."""
    if not isinstance(action, dict) or len(action) != 1:
        return action, []
    name, value = next(iter(action.items()))
    done = []
    known = ALIASES.get(str(name).lower())
    if known:
        done.append(f'{name} -> {known}'); name = known
    main = MAIN_PARAMETER.get(name)
    if main and not isinstance(value, (dict, list, type(None))):
        done.append(f'{name}: bare value -> {main}'); value = {main: value}
    elif main and isinstance(value, dict) and main not in value and name in value and not isinstance(value[name], (dict, list)):
        done.append(f'{name}.{name} -> {name}.{main}'); value = {main: value[name], **{k: v for k, v in value.items() if k != name}}
    if name == 'scroll' and isinstance(value, dict):
        pages = value.get('pages')
        if isinstance(pages, (int, float)) and not isinstance(pages, bool) and pages > MAX_SCROLL_PAGES:
            meant = min(round(pages/VIEWPORT_HEIGHT, 2) if pages >= PIXELS_FROM else pages, MAX_SCROLL_PAGES)
            done.append(f'scroll.pages {pages} -> {float(meant)}'); value = dict(value, pages=float(meant))
    return {name: value}, done


def repair(answer):
    """(answer with repaired actions, repairs). `answer` is the parsed JSON object."""
    actions = answer.get('action')
    if isinstance(actions, dict):
        actions, repairs = [actions], ['action: object -> list']
    elif isinstance(actions, list):
        repairs = []
    else:
        return answer, []
    fixed = []
    for action in actions:
        action, done = repair_action(action)
        fixed.append(action); repairs += done
    return dict(answer, action=fixed), repairs


def format_feedback(raw, error):
    """What the actor is told when its answer still cannot be read."""
    text = (raw or '').strip()
    if not text or text[-1] not in '}`':
        problem = 'Your answer was cut off before the end. Keep every field to one short sentence and leave "plan_update" out.'
    elif '"action"' not in text:
        problem = 'Your answer had no "action" list, so nothing could be done.'
    else:
        problem = 'Your answer could not be read: ' + str(error).splitlines()[0][:200]
    example = json.dumps({'evaluation_previous_goal': '...', 'memory': '...', 'next_goal': '...', 'action': [{'click': {'index': 12}}]})
    return problem + ' Answer again with one JSON object that has an "action" list with exactly one action, for example ' + example
