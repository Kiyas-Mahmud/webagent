"""Baseline vs ours on the real-website suite: freeze a plan, run it resumably, report.

  freeze  --out DIR [--repeats 2]   fixed plan: tasks, order, settings, source hashes
  run     DIR                       runs missing episodes; safe to stop and rerun
  report  DIR                       paired completion analysis

Baseline = native Browser Use + frozen Qwen2.5-VL-7B base (system A).
Ours     = the same agent + P1 trained assessment/recovery + P4 experience memory (C).
SeeAct   = the unmodified SeeAct agent (OSU, ICML 2024) with the same frozen actor (S);
           no assessment, recovery or memory. Optional: `freeze --systems A S`.
SeeAct+Ours = SeeAct with the same framework attached (T): `freeze --systems S T`.
Six configurations of one agent: `freeze --agent browser_use` or `--agent seeact`
(ablation.py lists them). On a 16 GB GPU add `--backend qwen25_shared`; the backend is
part of the plan, so every configuration of a run uses the same one.
Systems run next to each other per task, in reversed order on the next repeat, so site
drift hits them equally. Each system with memory has its own store in DIR/memory/<system>,
which starts empty and learns during the run.
Completion comes only from the task's URL rule; it never reaches the agent.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from web_agent.eval.task2.ablation import AGENTS, CONFIGURATIONS, analyse, exact_sign_p, print_analysis
from web_agent.eval.task2.campaign import BROWSER_PYTHON, ROOT
from web_agent.eval.task2.ipc import Worker
from web_agent.eval.task2 import webfarm_v4

SYSTEMS = {system: c.name for system, c in CONFIGURATIONS.items()}
BACKENDS = ('qwen25', 'qwen25_shared')
SEEACT_PYTHON = ROOT/'.task2-assets/seeact-env/bin/python'
SETTINGS = ROOT/'configs/eval/task2/qwen25_v1.json'
WEB_TASKS = ROOT/'configs/eval/task2/web_tasks_v3.json'
CALIBRATION = Path('/home/aiub/kiyas/table2-evidence/p4-qwen25-embeddings-v1/manifest.json')
SOURCES = ['src/web_agent/eval/task2/live.py', 'src/web_agent/eval/task2/web_worker.py',
           'src/web_agent/eval/task2/native_model.py', 'src/web_agent/eval/task2/model_worker.py',
           'src/web_agent/eval/task2/assessment.py', 'src/web_agent/eval/task2/elements.py',
           'src/web_agent/memory/experience.py', 'scripts/compare_agents.py',
           'src/web_agent/eval/task2/seeact_live.py', 'src/web_agent/eval/task2/seeact_worker.py',
           'src/web_agent/eval/task2/seeact_common.py', 'src/web_agent/eval/task2/seeact_framework.py',
           'src/web_agent/eval/task2/ablation.py', 'src/web_agent/eval/task2/shared_model.py',
           'src/web_agent/eval/task1/qwen25_backends.py', 'src/web_agent/eval/task2/webfarm_v4.py',
           'src/web_agent/eval/task2/finish_check.py', 'src/web_agent/eval/task2/page_match.py',
           'src/web_agent/eval/task2/output_repair.py', 'src/web_agent/eval/task2/site_pages.py',
           'configs/eval/task2/web_tasks_v3.json', 'configs/eval/task2/qwen25_v1.json']


SEEN_BY_V4 = ('web-tasks-v2', 'web-tasks-v3')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(out, repeats, only=None, systems=('A', 'C'), backend='qwen25', off=()):
    systems = tuple(systems)
    if not systems or any(s not in SYSTEMS for s in systems):
        raise SystemExit('systems must be one or more of '+', '.join(SYSTEMS)+' (a single system is for pilots only)')
    if len(set(systems)) != len(systems) or backend not in BACKENDS:
        raise SystemExit('repeated system, or backend not one of '+', '.join(BACKENDS))
    suite = json.loads(WEB_TASKS.read_text())
    unknown = set(only or ())-{t['id'] for t in suite['tasks']}
    if unknown:
        raise SystemExit('unknown task ids: '+', '.join(sorted(unknown)))
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    if only:
        suite['tasks'] = [t for t in suite['tasks'] if t['id'] in only]
    base = json.loads(SETTINGS.read_text())
    calibration = json.loads(CALIBRATION.read_text())
    settings = dict(base['settings'], actor_label=base['actor_label'], max_agent_steps=15, memory_mode='experience', repeat_rule=3, v4=webfarm_v4.frozen(off),
                    experience_memory={'directory': str(out/'memory'), 'threshold': calibration['admission_threshold'], 'write': True})
    settings['budget'] = dict(settings['budget'], max_executor_requests=15)
    # WebFARM v4 was designed from the logs of all 92 tasks of this suite, its held-out part included:
    # for v4 every one of them is a development task. `v3_split` keeps the old label.
    seen = suite['suite'] in SEEN_BY_V4
    order = []
    for repeat in range(repeats):
        for task in suite['tasks']:
            run_order = systems if repeat % 2 == 0 else tuple(reversed(systems))
            order += [{'repeat': repeat, 'task': task['id'], 'goal': task['goal'], 'system': s,
                       'split': 'development' if seen else task.get('split', 'development'),
                       **({'v3_split': task.get('split', 'development')} if seen else {})} for s in run_order]
    plan = {'schema': 'web-comparison-v2', 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'repeats': repeats,
            'systems': {s: SYSTEMS[s] for s in systems}, 'model_backend': backend, 'settings': settings, 'suite': suite['suite'], 'episodes': order,
            'sources': {p: sha(ROOT/p) for p in SOURCES},
            'analysis': 'completion = URL rule. One unit per task (its repeats added up), exact two-sided sign test. Primary: full WebFARM '
                        'vs the agent alone. Secondary: full WebFARM vs configurations 2-5, and 5 vs 2 '
                        '(WebFARM without memory vs simple rules; v4 also adds the page-return rule and the finish check there), '
                        'Holm-adjusted together. Development and held-out '
                        'tasks are also reported separately. Episode-level pairs are kept for comparison with the October runs.'}
    (out/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    print(f'frozen {len(order)} episodes ({len(suite["tasks"])} tasks x {repeats} repeats x {len(systems)} systems {systems}) -> {out}')


def settings_for(plan, system):
    """The plan's settings with this system's own memory store: configurations must not learn from each other."""
    memory = plan['settings']['experience_memory']
    return dict(plan['settings'], experience_memory=dict(memory, directory=str(Path(memory['directory'])/system)))


def folder_for(out, e):
    return out/'episodes'/f"{e['repeat']}-{e['task']}-{e['system']}"


async def run(out):
    from web_agent.eval.task2.live import episode
    from web_agent.eval.task2.seeact_live import seeact_episode
    from web_agent.eval.task2.seeact_framework import seeact_framework_episode
    out = Path(out).resolve(); plan = json.loads((out/'plan.json').read_text())
    changed = [p for p, digest in plan['sources'].items() if sha(ROOT/p) != digest]
    if changed:
        raise SystemExit('Frozen source changed since freeze: '+', '.join(changed))
    todo = []
    for e in plan['episodes']:
        folder = folder_for(out, e)
        if (folder/'result.json').exists():
            continue
        if folder.exists():
            # Interrupted (shutdown or infrastructure error): keep it, never count it, rerun.
            keep = out/'interrupted'/f"{folder.name}-{time.strftime('%Y%m%dT%H%M%S')}"
            keep.parent.mkdir(exist_ok=True); shutil.move(str(folder), keep)
            with (out/'interrupted.jsonl').open('a') as log:
                log.write(json.dumps({'episode': folder.name, 'moved_to': str(keep), 'at': time.time()})+'\n')
        todo.append(e)
    total = len(plan['episodes']); done = total-len(todo)
    print(f'{done}/{total} already done; running {len(todo)}', flush=True)
    if not todo:
        return
    stamp = time.strftime('%Y%m%dT%H%M%S')
    model = Worker(ROOT/'.venv/bin/python', 'web_agent.eval.task2.model_worker', [plan.get('model_backend', 'qwen25')], out/f'model-{stamp}.log')
    browser = Worker(BROWSER_PYTHON, 'web_agent.eval.task2.web_worker', [out/'browser'/stamp], out/f'browser-{stamp}.log',
                     env={'PLAYWRIGHT_BROWSERS_PATH': '/home/aiub/kiyas/table2-inputs/miniwob-browsers'})
    seeact = None
    if any(CONFIGURATIONS[e['system']].agent == 'seeact' for e in todo):
        seeact = Worker(SEEACT_PYTHON, 'web_agent.eval.task2.seeact_worker', [], out/f'seeact-{stamp}.log')
        print('seeact worker:', seeact.call('ping'), flush=True)
    try:
        print('loading models (about 7 minutes)...', flush=True)
        await asyncio.to_thread(model.call, 'initialize', timeout=1200)
        for e in todo:
            done += 1
            settings, config = settings_for(plan, e['system']), CONFIGURATIONS[e['system']]
            block = {'task': e['task'], 'repeat_id': e['repeat'], 'browser_reset_seed': 0, 'goal': e['goal']}
            print(f"\n[{done}/{total}] {SYSTEMS[e['system']]:8s} {e['task']}  (repeat {e['repeat']})", flush=True)
            try:
                if config.agent == 'seeact' and config.detector is None:
                    r = await seeact_episode(block=block, root=folder_for(out, e), browser_worker=browser, model_worker=model,
                                             seeact_worker=seeact, settings=settings)
                elif config.agent == 'seeact':
                    r = await seeact_framework_episode(block=block, root=folder_for(out, e), browser_worker=browser, model_worker=model,
                                                       seeact_worker=seeact, settings=settings, system=e['system'])
                else:
                    r = await episode(system=e['system'], block=block, root=folder_for(out, e),
                                      browser_worker=browser, model_worker=model, settings=settings)
                print(f"   completed={r['completion']}  steps={r['agent_steps']}  recoveries={r['counters']['executed_recoveries']}  "
                      f"memory shown={r['counters']['memory_exposures']}  {r['elapsed_seconds']:.0f}s", flush=True)
            except Exception:
                print('   INFRASTRUCTURE ERROR (not a result; rerun on next `run`):\n'+traceback.format_exc(), flush=True)
    finally:
        browser.close(); model.close()
        if seeact is not None:
            seeact.close()
        # Browser Use leaves background tasks that block asyncio shutdown; every
        # episode is saved, so leave from inside the loop instead of hanging.
        print('run finished; episodes saved', flush=True)
        sys.stdout.flush(); sys.stderr.flush(); os._exit(0)


def report(out):
    out = Path(out).resolve(); plan = json.loads((out/'plan.json').read_text())
    results = {}
    for e in plan['episodes']:
        path = folder_for(out, e)/'result.json'
        if path.exists():
            results[(e['repeat'], e['task'], e['system'])] = json.loads(path.read_text())
    pairs = sorted({(r, t) for r, t, _ in results if (r, t, 'A') in results and (r, t, 'C') in results})
    improved = [p for p in pairs if results[p+('C',)]['completion'] and not results[p+('A',)]['completion']]
    worsened = [p for p in pairs if results[p+('A',)]['completion'] and not results[p+('C',)]['completion']]
    summary = {}
    for s, name in plan.get('systems', SYSTEMS).items():
        rs = [v for k, v in results.items() if k[2] == s]
        summary[name] = {'episodes': len(rs), 'completed': sum(r['completion'] for r in rs),
                         'recoveries': sum(r['counters']['executed_recoveries'] for r in rs),
                         'memory_shown': sum(r['counters']['memory_exposures'] for r in rs),
                         'memory_written': sum(r['counters'].get('memory_writes', 0) for r in rs),
                         'mean_seconds': round(sum(r['elapsed_seconds'] for r in rs)/max(len(rs), 1))}
    # Per split (development tasks were observed while designing recovery; held-out tasks were not).
    split_of = {e['task']: e.get('split', 'development') for e in plan['episodes']}
    by_split = {}
    for name in sorted(set(split_of.values())):
        ps = [p for p in pairs if split_of[p[1]] == name]
        imp = [p for p in improved if split_of[p[1]] == name]; wor = [p for p in worsened if split_of[p[1]] == name]
        a_fail = [p for p in ps if not results[p+('A',)]['completion']]
        a_ok = [p for p in ps if results[p+('A',)]['completion']]
        by_split[name] = {'pairs': len(ps), 'baseline_completed': len(a_ok), 'ours_completed': sum(results[p+('C',)]['completion'] for p in ps),
                          'helped': len(imp), 'hurt': len(wor), 'exact_sign_test_p': exact_sign_p(len(imp), len(wor)),
                          'rescue_rate_on_baseline_failures': (len(imp)/len(a_fail)) if a_fail else None,
                          'harm_rate_on_baseline_successes': (len(wor)/len(a_ok)) if a_ok else None}
    # Every other system against Browser Use alone (S = raw SeeAct), same paired test.
    versus_baseline = {}
    for s, name in plan.get('systems', SYSTEMS).items():
        if s == 'A':
            continue
        ps = sorted({(r, t) for r, t, _ in results if (r, t, 'A') in results and (r, t, s) in results})
        better = [p for p in ps if results[p+(s,)]['completion'] and not results[p+('A',)]['completion']]
        worse = [p for p in ps if results[p+('A',)]['completion'] and not results[p+(s,)]['completion']]
        versus_baseline[name] = {'pairs': len(ps), 'baseline_completed': sum(results[p+('A',)]['completion'] for p in ps),
                                 'completed': sum(results[p+(s,)]['completion'] for p in ps), 'better': len(better), 'worse': len(worse),
                                 'exact_sign_test_p': exact_sign_p(len(better), len(worse))}
    seeact_pairs = None
    if {'S', 'T'} <= set(plan.get('systems', SYSTEMS)):
        ps = sorted({(r, t) for r, t, _ in results if (r, t, 'S') in results and (r, t, 'T') in results})
        helped = [p for p in ps if results[p+('T',)]['completion'] and not results[p+('S',)]['completion']]
        hurt = [p for p in ps if results[p+('S',)]['completion'] and not results[p+('T',)]['completion']]
        s_fail = [p for p in ps if not results[p+('S',)]['completion']]; s_ok = [p for p in ps if results[p+('S',)]['completion']]
        seeact_pairs = {'pairs': len(ps), 'seeact_completed': len(s_ok), 'seeact_ours_completed': sum(results[p+('T',)]['completion'] for p in ps),
                        'helped': len(helped), 'hurt': len(hurt), 'exact_sign_test_p': exact_sign_p(len(helped), len(hurt)),
                        'rescue_rate_on_seeact_failures': (len(helped)/len(s_fail)) if s_fail else None,
                        'harm_rate_on_seeact_successes': (len(hurt)/len(s_ok)) if s_ok else None,
                        'helped_pairs': [list(p) for p in helped], 'hurt_pairs': [list(p) for p in hurt]}
    configurations = analyse(results, plan.get('systems', SYSTEMS), split_of, plan['repeats'])
    result = {'configurations': configurations, 'planned_episodes': len(plan['episodes']), 'finished_episodes': len(results), 'pairs': len(pairs), 'by_split': by_split,
              'versus_baseline': versus_baseline, 'seeact_pairs': seeact_pairs,
              'summary': summary, 'ours_minus_baseline': (len(improved)-len(worsened))/len(pairs) if pairs else None,
              'improved_pairs': [list(p) for p in improved], 'worsened_pairs': [list(p) for p in worsened],
              'exact_sign_test_p': exact_sign_p(len(improved), len(worsened))}
    (out/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    print(f"episodes finished {len(results)}/{len(plan['episodes'])}, complete pairs {len(pairs)}")
    for name, s in summary.items():
        print(f"  {name:8s} completed {s['completed']}/{s['episodes']}  recoveries {s['recoveries']}  "
              f"memory shown {s['memory_shown']} written {s['memory_written']}  mean {s['mean_seconds']}s/episode")
    print(f"  pairs: ours better {len(improved)}, baseline better {len(worsened)}, same {len(pairs)-len(improved)-len(worsened)}  "
          f"exact sign test p = {result['exact_sign_test_p']:.3f}")
    for name, v in versus_baseline.items():
        if name != 'ours':
            print(f"  {name} vs baseline: pairs {v['pairs']}  baseline {v['baseline_completed']}  {name} {v['completed']}  "
                  f"better {v['better']} worse {v['worse']}  p = {v['exact_sign_test_p']:.3f}")
    if seeact_pairs:
        q = seeact_pairs
        print(f"  SeeAct pairs: {q['pairs']}  seeact {q['seeact_completed']}  seeact+ours {q['seeact_ours_completed']}  "
              f"helped {q['helped']} hurt {q['hurt']}  p = {q['exact_sign_test_p']:.3f}")
    for name, b in by_split.items():
        rr = f"{b['rescue_rate_on_baseline_failures']:.0%}" if b['rescue_rate_on_baseline_failures'] is not None else 'n/a'
        hr = f"{b['harm_rate_on_baseline_successes']:.0%}" if b['harm_rate_on_baseline_successes'] is not None else 'n/a'
        print(f"  [{name}] pairs {b['pairs']}  baseline {b['baseline_completed']}  ours {b['ours_completed']}  "
              f"helped {b['helped']} hurt {b['hurt']}  p = {b['exact_sign_test_p']:.3f}  rescue {rr}  harm {hr}")
    print_analysis(configurations)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    f = sub.add_parser('freeze'); f.add_argument('--out', required=True); f.add_argument('--repeats', type=int, default=2)
    f.add_argument('--tasks', nargs='*', help='subset of task ids (smoke tests only)')
    f.add_argument('--off', nargs='*', default=[], choices=webfarm_v4.SWITCHES, help='WebFARM v4 parts to switch off (development runs only)')
    which = f.add_mutually_exclusive_group()
    which.add_argument('--systems', nargs='+', default=['A', 'C'], help='systems to run: '+' '.join(SYSTEMS))
    which.add_argument('--agent', choices=list(AGENTS), help='all six configurations of one agent')
    f.add_argument('--backend', choices=BACKENDS, default='qwen25', help='qwen25_shared: one model copy, for 16 GB GPUs')
    sub.add_parser('run').add_argument('dir')
    sub.add_parser('report').add_argument('dir')
    args = parser.parse_args()
    os.environ['ANONYMIZED_TELEMETRY'] = 'false'
    os.environ['BROWSER_USE_CONFIG_DIR'] = str(ROOT/'.task2-assets/browser-use-config')
    if args.command == 'freeze':
        freeze(args.out, args.repeats, args.tasks, AGENTS[args.agent] if args.agent else args.systems, args.backend, args.off)
    elif args.command == 'report':
        report(args.dir)
    else:
        try:
            asyncio.run(run(args.dir))
        except BaseException:
            traceback.print_exc()
        # Browser Use leaves background tasks that block asyncio shutdown; results are saved.
        sys.stdout.flush(); sys.stderr.flush(); os._exit(0)


if __name__ == '__main__':
    main()
