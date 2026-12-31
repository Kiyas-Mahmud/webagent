"""Finish check: is the task really done when the agent says so? (WebFARM v4, 2026-12-31)

Part of the guard (configurations 5 and 6). The agent may stop only when
  * it says the task is done, and
  * no link says exactly what the task asks for while the open page does not
    (page_match.exact_link, no model call), and
  * the frozen actor model, shown the open page next to the task and the closest
    other pages it could open, confirms it.
An agent that gives up while steps are left is sent back to work without a model
call. A refused finish is handled like a failure: a note with page facts and
recovery options. An agent that turns the options down and says "done" again in the
same step has to pick one of them. After `finish_limit` refusals its word is final.

The check sees the goal text, the screenshot, title and address, never the
completion rule. Because the harness ends an episode by itself on the target
page (v4 scores without the one-step delay of v3.4), every finish the agent declares there is wrong and a check that always
refuses would look perfect. So its error on correct pages must be measured and
reported too: scripts/check_finish.py.
"""
import re

from web_agent.eval.task2.page_match import exact_link


def claim_of(native):
    """The agent's `done` parameters, or None when the action is something else."""
    return (native.get('done') or {}) if isinstance(native, dict) and 'done' in native else None


def question(goal, facts):
    lines = [f'Task: {goal}', '', 'The agent says the task is finished. The page that is open now (see the screenshot):',
             f"  title: {facts.get('title') or '(none)'}", f"  address: {facts.get('url')}"]
    links = facts.get('goal_links') or []
    if links:
        lines += ['', 'Other pages that could be opened from here:']
        lines += [f"  - '{l['text'] or l['href']}' ({l['href']})" for l in links]
    lines += ['', 'Is the page that is open now exactly the page the task asks for? A page that is only related, more general or '
              'more specific, an error page, or a page from which the asked page still has to be opened does not count.',
              'Reply with only YES or NO.']
    return '\n'.join(lines)


def confirmed(raw):
    """True for YES, False for NO, None when the reply is neither (the finish is then allowed)."""
    found = re.search(r'\b(yes|no)\b', str(raw).lower())
    return None if found is None else found.group(1) == 'yes'


def refusal(kind, facts):
    """Note shown with the recovery options, in the same shape as a recovery note."""
    link = exact_link(facts)
    if kind == 'gave_up':
        text = 'FINISH CHECK: do not stop yet. The task is not done and there are steps left.'
    else:
        text = ('FINISH CHECK: the task is not finished. The open page'
                + (f" '{facts['title']}'" if facts.get('title') else '') + f" ({facts.get('url')}) is not the page the task asks for."
                + (f" The link '{link['text'] or link['href']}' ({link['href']}) fits the task better." if link else ''))
    return {'schema': 'task2.recovery_note.v3', 'text': text + '\nChoose the next action that leads to the asked page.',
            'facts': facts, 'finish_check': kind}
