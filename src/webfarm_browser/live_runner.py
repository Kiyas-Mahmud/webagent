"""Long-lived live agent runner: the research loop on tasks typed into the WebFARM Browser.

Runs in the Browser Use environment (``.task2-assets/browser-use-env``, PYTHONPATH=src), started
and fed by the server. Loads the WebFARM model worker once (actor + trained assessor + memory
encoder, as ``scripts/run_agent.py``), then runs one task at a time with the unchanged research
loop ``live.episode()`` (system C, recovery v3.3, experience memory), writing the usual per-step
records into the session's ``run/`` directory; the server turns those into UI events.

Protocol, JSON lines.
  stdin:  {"cmd": "run", "session_id", "goal", "start_url" (or null: stay on the page), "run_dir", "image_root", "cdp_url"}
          {"cmd": "stop", "session_id"}        {"cmd": "quit"}
  stdout: WEBFARM:{"type": "loading" | "ready" | "started" | "finished" | "stopped" | "failed" | "busy", ...}
"""
import asyncio
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

from web_agent.eval.task2.campaign import BROWSER_PYTHON, ROOT
from web_agent.eval.task2.ipc import Worker
from webfarm_browser.repair import repair_actor_output
from webfarm_browser.supervisor import Supervisor, image_part, search_query

SETTINGS = json.loads((ROOT/'configs/eval/task2/qwen25_v1.json').read_text())
CALIBRATION = Path('/home/aiub/kiyas/table2-evidence/p4-qwen25-embeddings-v1/manifest.json')
PLAYWRIGHT_BROWSERS = '/home/aiub/kiyas/table2-inputs/miniwob-browsers'
MAX_STEPS = int(os.environ.get('WEBFARM_MAX_STEPS', '20'))


def say(**message):
    print('WEBFARM:'+json.dumps(message), flush=True)


class Serial:
    """One request at a time per worker. A stopped episode can leave a model call running in its
    thread; the next task's first call then waits for it instead of interleaving on the pipe."""

    def __init__(self, worker):
        self.worker, self.lock = worker, threading.Lock()

    def call(self, op, **kwargs):
        with self.lock:
            return self.worker.call(op, **kwargs)

    def close(self):
        self.worker.close()


class LiveModel(Serial):
    """The model worker, with three product additions (each logged in the run's records):
    - actor answers repaired for the known slips (``repair.py``);
    - ``generate`` served by vLLM when ``WEBFARM_ACTOR_URL`` is set (``actor_client.py``), so the actor no
      longer waits behind the assessor on one pipe;
    - P1 verdicts reviewed by the supervisor for loops P1 cannot see (``supervisor.review_assessment``)."""

    def __init__(self, worker, actor=None):
        super().__init__(worker)
        self.actor, self.supervisor = actor, None

    def call(self, op, **kwargs):
        if op == 'generate' and self.actor is not None:
            result = self.actor.generate(kwargs['request'])
        else:
            result = super().call(op, **kwargs)
        if op == 'generate':
            schema = (kwargs.get('request') or {}).get('output_schema')
            if schema and isinstance(result, dict) and result.get('raw_response'):
                text, repairs = repair_actor_output(result['raw_response'], schema)
                if repairs:
                    result = dict(result, raw_response=text, raw_response_original=result['raw_response'], repairs=repairs)
        elif op == 'assess' and self.supervisor is not None:
            result = self.supervisor.review_assessment(kwargs['transition'], result)
        return result


class LiveBrowser(Serial):
    """``live.episode()`` resets with a benchmark task id; add this task's goal and start page. The
    loop's ``score`` (its independent termination check) asks the supervisor whether the task is done."""

    def __init__(self, worker):
        super().__init__(worker)
        self.task = None
        self.run_dir = None
        self.supervisor = None

    def raw(self, op, **kwargs):
        return super().call(op, **kwargs)

    def call(self, op, **kwargs):
        if op == 'reset':
            kwargs.update(self.task)
            value = super().call(op, **kwargs)
            if self.supervisor is not None:
                self.supervisor.reset(self.task['goal'], self.run_dir, value.get('url'))
            return value
        value = super().call(op, **kwargs)
        if op == 'observe' and self.supervisor is not None:
            self.supervisor.observed(value)
        if op == 'score' and self.supervisor is not None and self.supervisor.check_after_step():
            value = dict(value, terminated=True, raw_reward=1.0, binary_reward=1.0, supervisor='complete')
        return value


def supervised_actor_class(supervisor, browser):
    """The research loop's actor wrapper with the supervisor's done check in its guard hook."""
    from web_agent.eval.task2.native_model import LocalInternVL

    class SupervisedActor(LocalInternVL):
        last_messages = None

        @property
        def guard(self):
            return self.__dict__.get('_guard')

        @guard.setter
        def guard(self, check):
            if check is None:
                self.__dict__['_guard'] = None
                return

            async def guarded(completion):
                reason = await check(completion)
                if reason:
                    return reason
                info = await asyncio.to_thread(browser.raw, 'info')
                return await supervisor.check_done(completion, image_part(self.last_messages), info)
            self.__dict__['_guard'] = guarded

        async def ainvoke(self, messages, output_format=None, **kwargs):
            await self.ready()
            self.last_messages = messages
            self.advice = supervisor.advise(self.advice)
            result = await super().ainvoke(messages, output_format, **kwargs)
            supervisor.note_actor(result.completion)
            return result

    return SupervisedActor


def settings(home):
    calibration = json.loads(CALIBRATION.read_text())
    out = dict(SETTINGS['settings'], actor_label=SETTINGS['actor_label'], max_agent_steps=MAX_STEPS)
    out['budget'] = dict(out['budget'], max_executor_requests=MAX_STEPS)
    out.update(memory_mode='experience', experience_memory={
        'directory': str(home/'memory'), 'threshold': calibration['admission_threshold'], 'write': True})
    return out


WARMUP = ROOT/'.task2-assets/comparison/web-v3/episodes/0-wikipedia-wiki-marie-curie-C/assessment-0000.json'


def warm_assessor(model):
    """Load the assessor with one recorded transition (the worker loads lazily on first use); without
    the recorded episode, fall back to the worker's full initialisation."""
    record = json.loads(WARMUP.read_text()) if WARMUP.exists() else None
    roots = sorted((ROOT/'.task2-assets/comparison/web-v3/browser').glob('*/' + record['transition']['episode_id'])) \
        if record else []
    if not roots:
        return Serial.call(model, 'initialize', timeout=1800)
    Serial.call(model, 'assess', transition=record['transition'], image_root=str(roots[0]), timeout=1800)


async def main():
    home = Path(sys.argv[1]).expanduser().resolve()
    logs = home/'runner'
    logs.mkdir(parents=True, exist_ok=True)
    os.environ['ANONYMIZED_TELEMETRY'] = 'false'
    os.environ['BROWSER_USE_CONFIG_DIR'] = str(ROOT/'.task2-assets/browser-use-config')
    from web_agent.eval.task2.live import episode

    from web_agent.eval.task2 import live as research
    from webfarm_browser.actor_client import VllmActor

    stamp = time.strftime('%Y%m%dT%H%M%S')
    actor = VllmActor() if os.environ.get('WEBFARM_ACTOR_URL') else None
    model = LiveModel(Worker(ROOT/'.venv/bin/python', 'web_agent.eval.task2.model_worker', [SETTINGS['backend']],
                             logs/f'model-{stamp}.log'), actor)
    browser = LiveBrowser(Worker(BROWSER_PYTHON, 'webfarm_browser.live_web_worker', [],
                                 logs/f'browser-{stamp}.log', env={'PLAYWRIGHT_BROWSERS_PATH': PLAYWRIGHT_BROWSERS}))
    supervisor = Supervisor(ask=lambda request: model.call('generate', request=request)['raw_response'],
                            page=lambda kind: browser.raw(kind))
    if os.environ.get('WEBFARM_SUPERVISOR', '1') != '0':
        model.supervisor = browser.supervisor = supervisor
        research.LocalInternVL = supervised_actor_class(supervisor, browser)
        research.search_query = search_query
    config = settings(home)
    say(type='loading', actor='vllm' if actor else 'hf4bit')
    try:
        if actor is not None:
            # The actor is served elsewhere: load only the assessor (P1 + P4 heads), with one warm-up pass.
            await asyncio.to_thread(warm_assessor, model)
        else:
            await asyncio.to_thread(model.call, 'initialize', timeout=1800)
    except Exception:
        say(type='failed', session_id=None, error='model worker failed to load', detail=traceback.format_exc()[-2000:])
        raise
    say(type='ready', max_steps=MAX_STEPS, actor='vllm' if actor else 'hf4bit')

    current = {'task': None, 'session_id': None}
    counter = 0

    async def run(message):
        nonlocal counter
        counter += 1
        session_id = message['session_id']
        browser.task = {'goal': message['goal'], 'start_url': message.get('start_url'),
                        'image_root': message['image_root'], 'cdp_url': message['cdp_url']}
        browser.run_dir = message['run_dir']
        block = {'task': 'live', 'repeat_id': counter, 'browser_reset_seed': 0, 'goal': message['goal']}
        say(type='started', session_id=session_id)
        try:
            result = await episode(system='C', block=block, root=Path(message['run_dir']),
                                   browser_worker=browser, model_worker=model, settings=config)
            say(type='finished', session_id=session_id, stop_reason=result['stop_reason'], steps=result['agent_steps'])
        except asyncio.CancelledError:
            say(type='stopped', session_id=session_id)
        except Exception as exc:
            say(type='failed', session_id=session_id, error=str(exc)[:300], detail=traceback.format_exc()[-2000:])
        finally:
            current['task'] = current['session_id'] = None

    reader = asyncio.StreamReader()
    await asyncio.get_running_loop().connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    while line := await reader.readline():
        try:
            message = json.loads(line)
        except ValueError:
            continue
        cmd = message.get('cmd')
        if cmd == 'run':
            if current['task'] is not None:
                say(type='busy', session_id=message.get('session_id'))
                continue
            current['session_id'] = message['session_id']
            current['task'] = asyncio.create_task(run(message))
        elif cmd == 'stop':
            if current['task'] is not None and current['session_id'] == message.get('session_id'):
                current['task'].cancel()
        elif cmd == 'quit':
            break
    if current['task'] is not None:
        current['task'].cancel()
    browser.close()
    model.close()


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except BaseException:
        traceback.print_exc()
    finally:
        # Browser Use leaves background tasks alive after its session stops (as in run_agent.py).
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)
