"""Switches and shared helpers of WebFARM v4, used by the Browser Use and the SeeAct loop.

`settings['v4']` holds the switches; without it both loops behave as v3.4. Which
configuration gets what (numbers as in ablation.py):

  output_repair   all six (Browser Use only: SeeAct has its own answer format)
  link_ranking    2-6, everything that offers recovery options
  search_steps    2-6: another search text after one that did not lead on, wait for the results
                  to load, and do not offer an address again that the agent already opened itself
  focus_clicks    3-6: a click that only puts the cursor into a text field is not judged. The trained
                  assessor called all 22 of them in the v3.4 runs a sure failure
  detector_rules  3-6: page_unchanged next to repeat_rule, so the detector covers configuration 2
  page_returns    3-6: coming back to a page for the n-th time is a failure
  finish_check    5 and 6, as part of the guard; finish_limit refusals per episode
  site_memory     4 and 6, as part of the memory

Configuration 2 therefore stays "simple rules + recovery + repeat guard" and gains
only what every configuration with options gains.
"""
import re

from web_agent.eval.task2.ablation import RepeatRule
from web_agent.eval.task2.page_match import search_query
from web_agent.eval.task2.site_pages import SitePages

DEFAULTS = {'output_repair': True, 'link_ranking': True, 'search_steps': True, 'focus_clicks': True, 'detector_rules': True, 'page_returns': 3,
            'finish_check': True, 'finish_limit': 3, 'site_memory': True}
NOT_TEXT = ('submit', 'button', 'reset', 'image', 'checkbox', 'radio', 'file', 'range', 'color')
SWITCHES = tuple(k for k in DEFAULTS if k != 'finish_limit')


def frozen(off=()):
    """The settings block for a new plan, with the named parts switched off (development runs)."""
    unknown = set(off)-set(SWITCHES)
    if unknown:
        raise ValueError('Unknown WebFARM v4 part: '+', '.join(sorted(unknown)))
    return {k: (None if k == 'page_returns' else False) if k in off else v for k, v in DEFAULTS.items()}


class Parts:
    """The v4 parts that one configuration uses in one episode."""

    def __init__(self, settings, config, *, episode_id, goal):
        v4 = settings.get('v4') or {}
        if v4 and set(v4) != set(DEFAULTS):
            raise ValueError('settings.v4 must name every part')
        trained = config.detector == 'trained'
        self.on = bool(v4)
        self.output_repair = bool(v4.get('output_repair'))
        self.link_ranking = bool(v4.get('link_ranking')) and config.detector is not None
        self.search_steps = bool(v4.get('search_steps')) and self.link_ranking
        self.focus_clicks = bool(v4.get('focus_clicks')) and trained
        self.unchanged = bool(v4.get('detector_rules')) and trained
        self.returns = v4.get('page_returns') if trained else None
        self.finish_limit = v4.get('finish_limit', 0) if v4.get('finish_check') and trained and config.guard else 0
        self.site_memory = bool(v4.get('site_memory')) and config.memory
        self.episode_id, self.goal = episode_id, goal
        self.wrong = []  # pages on which this episode's finish was refused: not offered again
        self.visited = []  # addresses this episode opened with navigate
        self.searches = 0  # recovery searches submitted
        self.pages = SitePages(settings['experience_memory']['directory']) if self.site_memory else None

    def detector(self, settings, same_action, page_path):
        return RepeatRule(same_action, page_path, settings['repeat_rule'], unchanged=self.unchanged, returns=self.returns)

    def facts_request(self, url, exclude=(), results=False):
        """Extra arguments of the browser worker's `facts` call; `exclude` holds for this call only. `results`: a search was just submitted."""
        if not self.link_ranking:
            return {}
        return {'ranking': 'v4', 'known': self.pages.known(url, goal=self.goal, episode_id=self.episode_id) if self.pages else [],
                'exclude': [*self.wrong, *self.visited, *exclude], **({'settle': True} if results and self.search_steps else {})}

    def executed(self, action):
        """Note an action that was carried out."""
        if self.search_steps and action['action_type'] == 'NAVIGATE' and action['value']:
            self.visited.append(action['value'])

    def query(self, goal, url, old):
        """The search text to offer now, '' for none. `old` is the v3 function."""
        return search_query(goal, url, self.searches if self.search_steps else 0) if self.link_ranking else old(goal, url)

    def focus_click(self, assessment, action, element):
        """True for a failure verdict of the trained model on a click into a text field."""
        element = element or {}
        return (self.focus_clicks and not assessment.get('rule') and assessment['signals']['outcome_label'] == 'FAILURE'
                and action['action_type'] == 'CLICK' and element.get('tag') in ('input', 'textarea')
                and (element.get('attributes') or {}).get('type') not in NOT_TEXT
                and not re.search(r'type="?('+'|'.join(NOT_TEXT)+')', str(action['target'])))  # SeeAct names the type in the target

    def memory_request(self, before_url, start_url):
        """Where a failure is stored and looked up: v3 used the start page of the task."""
        here = before_url if str(before_url).startswith('http') else start_url
        return {'url': here, 'goal': self.goal, 'scope': 'site', 'start_url': start_url} if self.site_memory else {'url': start_url}

    def keep_page(self, before, after, start_url):
        """Remember the page a successful step opened. True when it was stored."""
        if not self.pages or (before.get('url') or '').split('#')[0] == (after.get('url') or '').split('#')[0]:
            return False
        return self.pages.add(after.get('url'), after.get('title'), start_url=start_url, goal=self.goal, episode_id=self.episode_id)


def known_shown(facts):
    return any(link.get('known') for link in (facts or {}).get('goal_links') or [])


def block_failed(blocked, action, *, label, url, assessment, page_changed, detector):
    """Add what must not be repeated on the open page to `blocked`; returns how many entries were added."""
    if assessment.get('rule') == 'returned_page':
        # The last action was made on another page; here the ways out already taken are the dead ends,
        # by the same element or by address.
        out = [dict(item, url=url) for item in detector.opened_from(url)]
        out += [{'action_type': 'NAVIGATE', 'target': None, 'value': item['led_to'], 'xpath': None, 'url': url, 'label': 'navigate '+item['led_to']}
                for item in out if item['led_to']]
    elif action['action_type'] == 'SCROLL' and page_changed:
        return 0  # a scroll that moved the page is not a dead end even if judged unproductive
    else:
        out = [dict(action, url=url, label=label)]
    blocked.extend(out)
    return len(out)
