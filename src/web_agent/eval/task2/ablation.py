"""The six configurations run for each agent, the simple-rule failure detector, and their analysis.

  no.  Browser Use  SeeAct  who detects a failure  note + options  repeat guard  memory
  1    A            S       nobody                 -               -             -
  2    A2           S2      simple rules           yes             yes           -
  3    A3           S3      trained assessor       yes             -             -
  4    A4           S4      trained assessor       yes             -             yes
  5    A5           S5      trained assessor       yes             yes           -
  6    C            T       trained assessor       yes             yes           yes

A, C, S and T keep the ids of the October runs, and their behaviour unless the
settings contain `repeat_rule`. B is the older name of A5 in the MiniWoB campaigns.

`repeat_rule` (WebFARM v3.4, 2026-12-30): the trained assessor sees one step at a
time, so an action that changes the page but leads nowhere (opening and closing a
menu, scrolling on and on) looks successful every time. Configurations 3-6 then
also count: the third time the same action is made on a page is a failure.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Configuration:
    number: int
    agent: str
    name: str
    title: str
    detector: str | None = None   # None, 'rules' or 'trained'
    guard: bool = False
    memory: bool = False


def _six(agent, ids, names):
    title = {'browser_use': 'Browser Use', 'seeact': 'SeeAct'}[agent]
    parts = [(None, False, False, 'alone'), ('rules', True, False, '+ simple rules'),
             ('trained', False, False, '+ assessor and guidance'), ('trained', False, True, '+ WebFARM without guard'),
             ('trained', True, False, '+ WebFARM without memory'), ('trained', True, True, '+ WebFARM')]
    return {i: Configuration(n, agent, name, f'{title} {text}', detector, guard, memory)
            for n, (i, name, (detector, guard, memory, text)) in enumerate(zip(ids, names, parts), 1)}


CONFIGURATIONS = {
    **_six('browser_use', ('A', 'A2', 'A3', 'A4', 'A5', 'C'),
           ('baseline', 'rules', 'guidance', 'no_guard', 'no_memory', 'ours')),
    **_six('seeact', ('S', 'S2', 'S3', 'S4', 'S5', 'T'),
           ('seeact', 'seeact_rules', 'seeact_guidance', 'seeact_no_guard', 'seeact_no_memory', 'seeact_ours')),
}
AGENTS = {agent: tuple(s for s, c in CONFIGURATIONS.items() if c.agent == agent) for agent in ('browser_use', 'seeact')}


def configuration(system, agent):
    """The configuration behind a system id; 'B' is accepted for Browser Use only (MiniWoB campaigns)."""
    found = CONFIGURATIONS.get('A5' if system == 'B' else system)
    if found is None or found.agent != agent:
        raise ValueError(f'Unknown system for {agent}: {system}')
    return found


class RuleDetector:
    """Failure detection without a trained model (configuration 2).

    An executed action failed when
      page_unchanged   the screenshot and the address are the same before and after it, or
      repeated_action  it is at least the third time the same action was made on this page.
    The result has the shape of the trained assessment, so the note, options and
    guard that follow are the same code. There is no probability, hence no 0.9 gate
    and no confidence in the note.
    """
    REPEATS = 3

    def __init__(self, same_action, page_path):
        self.same_action, self.page_path = same_action, page_path
        self.page, self.made = None, []

    def assess(self, transition, *, identity, url_before, url_after):
        page = self.page_path(url_before)
        if page != self.page:
            self.page, self.made = page, []
        action = {'action_type': transition.action_type, 'target': transition.target, 'value': transition.value, 'xpath': identity}
        self.made.append(action)
        times = sum(self.same_action(item, action, identity) for item in self.made)
        rule = ('page_unchanged' if transition.before.sha256 == transition.after.sha256 and url_before == url_after else
                'repeated_action' if times >= self.REPEATS else None)
        return {'schema': 'task2.rule_assessment.v1', 'phase': transition.phase, 'episode_id': transition.episode_id,
                'action_id': transition.action_id, 'incident_id': transition.incident_id,
                'signals': {'outcome_label': 'FAILURE' if rule else 'SUCCESS'},
                'rule': rule, 'times_on_page': times, 'model_calls': 0}


class RepeatRule(RuleDetector):
    """The repeated-action rule on top of the trained assessor (configurations 3-6).

    WebFARM v4 adds two more: `unchanged`, the other simple rule (same screenshot and
    address), so the detector catches everything configuration 2 catches; and `returns`,
    a page the agent comes back to for the n-th time. Going round between pages looks
    successful step by step to the assessor and to both simple rules.

    It only adds failures. A step the assessor already calls a failure with at
    least `gate` confidence is returned unchanged; otherwise the trained output is
    kept under `trained` and the step is handled like a rule failure (no
    probability, hence no gate and no confidence in the note).
    """

    def __init__(self, same_action, page_path, repeats, *, unchanged=False, returns=None):
        super().__init__(same_action, page_path)
        for name, value in (('repeat_rule', repeats), ('page_returns', returns)):
            if value is not None and (type(value) is not int or value < 2) or name == 'repeat_rule' and value is None:
                raise ValueError(f'{name} must be a whole number of at least 2')
        self.REPEATS, self.unchanged, self.returns = repeats, unchanged, returns
        self.arrivals, self.left = {}, {}

    def apply(self, assessment, transition, *, identity, url_before, url_after, gate=None, label=''):
        ruled = super().assess(transition, identity=identity, url_before=url_before, url_after=url_after)
        times, before, after = ruled['times_on_page'], self.page_path(url_before), self.page_path(url_after)
        rule = 'repeated_action' if times >= self.REPEATS else ruled['rule'] if self.unchanged else None
        if not self.arrivals:
            self.arrivals[before] = 1
        if after != before:
            self.arrivals[after] = self.arrivals.get(after, 0)+1
            self.left.setdefault(before, []).append({'action_type': transition.action_type, 'target': transition.target,
                                                     'value': transition.value, 'xpath': identity, 'label': label, 'led_to': url_after})
            if self.returns and self.arrivals[after] >= self.returns:
                rule = 'returned_page'
        p = assessment.get('outcome_probabilities', {}).get('FAILURE')
        confident = assessment['signals']['outcome_label'] == 'FAILURE' and (
            transition.phase != 'interaction_assessment' or None in (p, gate) or p >= gate)
        if rule is None or confident and rule != 'returned_page':
            return assessment
        kept = {k: v for k, v in assessment.items() if k not in ('signals', 'outcome_probabilities')}
        return dict(kept, signals=dict(assessment['signals'], outcome_label='FAILURE'), rule=rule, times_on_page=times,
                    **({'arrivals': self.arrivals[after]} if rule == 'returned_page' else {}),
                    trained={'signals': assessment['signals'], 'outcome_probabilities': assessment.get('outcome_probabilities')})

    def opened_from(self, url):
        """Actions that already led away from this page, each once."""
        out = []
        for action in self.left.get(self.page_path(url), []):
            if not any(self.same_action(item, action, action['xpath']) for item in out):
                out.append(action)
        return out


def exact_sign_p(better, worse):
    n = better+worse
    if not n:
        return 1.0
    return min(1.0, 2*sum(math.comb(n, k) for k in range(min(better, worse)+1))/2**n)


def wilson(completed, n, z=1.959963984540054):
    if not n:
        return None
    p, d = completed/n, 1+z*z/n
    centre, half = (p+z*z/(2*n))/d, z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [centre-half, centre+half]


def holm(p_values):
    """Holm-adjusted p-values, in the given order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0]*len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values)-rank)*p_values[i]))
        adjusted[i] = running
    return adjusted


def compare(results, first, second, tasks, repeats):
    """`second` against `first`, one unit per task: the completions of its repeats are added up.

    Repeats of a task are not independent, so the test counts tasks, not episodes.
    Only tasks with every repeat finished in both systems are used.
    """
    better, worse, same = [], [], []
    for task in tasks:
        runs = [[results.get((r, task, s)) for r in range(repeats)] for s in (first, second)]
        if any(x is None for run in runs for x in run):
            continue
        a, b = (sum(bool(x['completion']) for x in run) for run in runs)
        (better if b > a else worse if b < a else same).append(task)
    return {'baseline': first, 'system': second, 'tasks': len(better)+len(worse)+len(same), 'better': len(better), 'worse': len(worse),
            'same': len(same), 'sign_test_p': exact_sign_p(len(better), len(worse)), 'better_tasks': better, 'worse_tasks': worse}


COUNTERS = ('assessments', 'executed_recoveries', 'option_choices', 'guard_blocks', 'guard_overrides',
            'memory_writes', 'memory_exposures', 'uncertain_failures', 'focus_clicks', 'finish_checks', 'finish_refused', 'known_pages_shown',
            'pages_kept', 'output_repairs', 'format_retries')


def analyse(results, systems, split_of, repeats):
    """Six-configuration analysis. `results` maps (repeat, task, system) to result.json contents.

    Primary comparison: full WebFARM against the agent alone. Secondary: full WebFARM
    against configurations 2-5, and 5 against 2, Holm-adjusted together. Until v3.4, 5 and 2
    differ only in who detects the failure. In v4, 5 also has the page-return rule and the
    finish check, so the pair compares WebFARM without memory with simple rules and does not
    isolate the trained assessor. The rest is descriptive.
    """
    scopes = {'all': list(split_of)}
    for split in sorted(set(split_of.values())):
        scopes[split] = [t for t in split_of if split_of[t] == split]
    out = {}
    for agent, ids in AGENTS.items():
        present = [s for s in ids if s in systems]
        if len(present) < 2:
            continue
        table = []
        for s in present:
            c = CONFIGURATIONS[s]
            row = {'number': c.number, 'system': s, 'title': c.title, 'scopes': {}}
            for scope, tasks in scopes.items():
                rs = [results[(r, t, s)] for t in tasks for r in range(repeats) if (r, t, s) in results]
                done = sum(bool(r['completion']) for r in rs)
                row['scopes'][scope] = {'episodes': len(rs), 'planned': len(tasks)*repeats, 'completed': done,
                                        'rate': done/len(rs) if rs else None, 'wilson_95': wilson(done, len(rs))}
            rs = [v for k, v in results.items() if k[2] == s]
            row['mean_seconds'] = sum(r['elapsed_seconds'] for r in rs)/len(rs) if rs else None
            row['counters'] = {k: {'total': sum(r['counters'].get(k, 0) for r in rs),
                                   'episodes': sum(r['counters'].get(k, 0) > 0 for r in rs)} for k in COUNTERS}
            table.append(row)
        alone, rules, no_memory, full = ids[0], ids[1], ids[4], ids[-1]
        comparisons = {}
        for scope, tasks in scopes.items():
            pair = lambda first, second: compare(results, first, second, tasks, repeats)
            block = {'primary': pair(alone, full) if {alone, full} <= set(present) else None,
                     'secondary': ([pair(s, full) for s in ids[1:-1] if s in present] if full in present else [])
                                  + ([pair(rules, no_memory)] if {rules, no_memory} <= set(present) else []),
                     'descriptive': [pair(alone, s) for s in ids[1:-1] if s in present] if alone in present else []}
            for entry, p in zip(block['secondary'], holm([e['sign_test_p'] for e in block['secondary']])):
                entry['holm_p'] = p
            comparisons[scope] = block
        out[agent] = {'configurations': table, 'comparisons': comparisons}
    return out


def print_analysis(analysis):
    for agent, block in analysis.items():
        print(f"\n{agent}: completion by configuration")
        for row in block['configurations']:
            cells = '  '.join(f"{scope} {v['completed']}/{v['episodes']}" + (f" ({v['rate']:.1%})" if v['episodes'] else '')
                              + ('' if v['episodes'] == v['planned'] else f" of {v['planned']} planned")
                              for scope, v in row['scopes'].items())
            c = row['counters']
            print(f"  {row['number']} {row['title']:38s} {cells}  | episodes with guard block {c['guard_blocks']['episodes']}, "
                  f"memory shown {c['memory_exposures']['episodes']}, known pages shown {c['known_pages_shown']['episodes']}, "
                  f"finish refused {c['finish_refused']['episodes']}")
        for scope, tests in block['comparisons'].items():
            print(f"  [{scope}] one unit per task")
            for kind in ('primary', 'secondary', 'descriptive'):
                for e in ([tests[kind]] if isinstance(tests[kind], dict) else tests[kind] or []):
                    print(f"    {kind:11s} {CONFIGURATIONS[e['system']].number} vs {CONFIGURATIONS[e['baseline']].number}: "
                          f"tasks {e['tasks']}  better {e['better']}  worse {e['worse']}  same {e['same']}  p = {e['sign_test_p']:.3f}"
                          + (f"  Holm p = {e['holm_p']:.3f}" if 'holm_p' in e else ''))
