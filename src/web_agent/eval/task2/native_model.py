"""Browser Use's real custom-LLM interface, with local-only inference transport."""
import asyncio
import json
from pathlib import Path
import re
import time
from web_agent.eval.task1.core import write_new
from web_agent.eval.task2.output_repair import format_feedback, repair

# Identical to upstream Browser Use 0.13.10 llm/ollama/chat.py (_JSON_FENCE_RE):
# only a fence enclosing the entire response is removed; the body is never edited.
_JSON_FENCE_RE = re.compile(r'\A```[ \t]*(?:json)?[ \t]*\r?\n(?P<body>.*?)\r?\n?```[ \t]*\Z', re.IGNORECASE | re.DOTALL)


def unwrap_native_fence(content):
    text = content.strip()
    match = _JSON_FENCE_RE.fullmatch(text)
    return match.group('body').strip() if match else text


def strict_object(raw):
    def unique(pairs):
        result = {}
        for key,value in pairs:
            if key in result:raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    def invalid(_):raise ValueError('Nonfinite JSON value')
    result = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)
    if not isinstance(result,dict):raise ValueError('Expected one bare JSON object')
    return result


class LocalInternVL:
    model = 'InternVL3.5-8B-HF-local-base'
    provider = 'task2-local'
    name = model
    model_name = model
    _verified_api_keys = True

    def __init__(self, worker, output, budget, label=None):
        if label:
            self.model = self.name = self.model_name = label
        self.worker = worker
        self.output = Path(output)
        self.budget = budget
        self.calls = 0
        self.advice = None
        self.memory_context = []
        self.memory_kind = 'training_labels'
        self.memory_exposures = 0
        self.infrastructure_error = None
        self.validation_feedback = None
        # v3: the previous step's assessment runs while Browser Use captures the next
        # page, and is awaited here, so the actor sees the page at the baseline's moment.
        self.pending = None
        # v3: async callable(completion) -> reason string if the proposal repeats an
        # action the assessor judged failed, else None. It blocks; it never substitutes.
        self.guard = None
        self.guard_regenerations = 2
        self.guard_blocks = 0
        self.guard_overrides = 0
        # v3.1: async callable(advice, followup) -> (context_text, [{'label','action','then'?}])
        # built from page facts after a confident failure. The actor answers with an
        # option number; the chosen action goes through Browser Use's own executor.
        self.options_provider = None
        self.followup = None
        self.option_choices = 0
        # v4: answer repair (all configurations) and the finish check, an async callable
        # (completion, messages, prefix) -> None or (refusal note, options offer or None).
        self.output_repair = False
        self.output_repairs = 0
        self.format_retries = 0
        self.finish_check = None
        self.finish_overrides = 0
        self.last_step = False

    async def ask(self, messages, text):
        """A short plain question about the newest screenshot; no action schema."""
        image = None
        for message in reversed(messages):
            content = message.model_dump(mode='json', exclude_none=True).get('content')
            parts = [p for p in content if isinstance(p, dict) and p.get('type') == 'image_url'] if isinstance(content, list) else []
            if parts:
                image = parts[-1]
                break
        return await self.generate({'messages': [{'role': 'user', 'content': ([image] if image else []) + [{'type': 'text', 'text': text}]}],
                                    'output_schema': None, 'advice': None, 'plain': True})

    def take_option(self, picked, output_format, why):
        self.option_choices += 1
        self.followup = picked.get('then')
        return output_format.model_validate({'evaluation_previous_goal': why, 'memory': 'Chose recovery option: ' + picked['label'],
                                             'next_goal': picked['label'], 'action': [picked['action']]}, strict=True)

    async def choose(self, prefix, messages, context, options, own=True):
        """Ask the actor to pick one recovery option by number; None means 'decide myself' (offered with `own`)."""
        lines = '\n'.join(f'{k}. {o["label"]}' for k, o in enumerate(options, 1))
        text = (context + '\n\nRecovery options for the next action:\n' + lines +
                ('\n0. None of these; I will choose my own action.\n' if own else '\n')+
                'Reply with only the number of the best option.')
        if not self.budget.available():
            return None
        self.budget.charge('actor_choice')
        result = await self.ask(messages, text)
        match = re.search(r'\d+', result['raw_response'])
        number = int(match.group()) if match else 0
        picked = options[number-1] if 1 <= number <= len(options) else None
        write_new(str(prefix)+'-choice.json', {'context': context, 'options': options, 'raw_response': result['raw_response'],
                                               'chosen': number, 'picked': picked})
        return picked

    async def ready(self):
        if self.pending is not None:
            pending, self.pending = self.pending, None
            await pending

    async def generate(self, request):
        try:
            return await asyncio.to_thread(self.worker.call,'generate',request=request)
        except Exception as exc:
            self.infrastructure_error=str(exc)
            raise

    def parse(self, raw, output_format):
        if not output_format:
            return raw
        value = strict_object(unwrap_native_fence(raw))
        if self.output_repair:
            value, repairs = repair(value)
            self.output_repairs += bool(repairs)
        # Preserve Browser Use's proposal contract. Its own
        # max_actions_per_step=1 selects the first action before execution,
        # and its own empty-action retry/noop handles an empty list.
        if not isinstance(value.get('action'),list):
            raise ValueError('A native action list is required')
        try:
            return output_format.model_validate(value, strict=True)
        except ValueError:
            if not self.output_repair or len(value['action']) < 2:
                raise
            # Only the first action would be executed; a broken later one must not lose it.
            return output_format.model_validate(dict(value, action=value['action'][:1]), strict=True)

    async def read(self, prefix, request, result, output_format):
        """Parse an answer; with output repair the actor is asked once more when that fails."""
        try:
            return self.parse(result['raw_response'], output_format), result
        except ValueError as exc:
            if not self.output_repair or not output_format or not self.budget.available():
                raise
            self.budget.charge('actor_format')
            self.format_retries += 1
            again = await self.generate(dict(request, previous_proposal_rejection={
                'stage': 'format', 'reason': format_feedback(result['raw_response'], exc)}))
            write_new(str(prefix)+'-format-raw.json', dict(again, first_error=str(exc), first_response=result['raw_response']))
            return self.parse(again['raw_response'], output_format), again

    async def ainvoke(self, messages, output_format=None, **kwargs):
        from browser_use.llm.views import ChatInvokeCompletion
        await self.ready()
        self.budget.charge('actor')
        self.calls += 1
        prefix = self.output / f'actor-{self.calls:04d}'
        request = {'messages':[m.model_dump(mode='json', exclude_none=True) for m in messages],
                   'output_schema':output_format.model_json_schema() if output_format else None,
                   'advice':self.advice, 'previous_proposal_rejection':self.validation_feedback}
        write_new(str(prefix)+'-started.json', {'request':request, 'started_at':time.time()})
        started = time.monotonic()
        if output_format and self.options_provider:
            offer = await self.options_provider(self.advice, self.followup)
            self.followup = None
            if offer:
                picked = await self.choose(prefix, messages, *offer)
                if picked is not None:
                    completion = self.take_option(picked, output_format, 'The failure monitor reported that the last action made no progress.')
                    write_new(str(prefix)+'-parsed.json', {'status':'valid','recovery_option':picked,
                        'native_proposal':completion.model_dump(mode='json',exclude_none=True)})
                    self.validation_feedback = None
                    return ChatInvokeCompletion(completion=completion, usage=None, stop_reason='end_turn')
        try:
            result = await self.generate(request)
            result['latency_seconds'] = time.monotonic()-started
            write_new(str(prefix)+'-raw.json', result)
            if not self.budget.available(0):
                raise ValueError('Episode deadline reached before browser execution')
            note = isinstance(self.advice, dict) and self.advice.get('schema') == 'task2.recovery_note.v3'
            if self.memory_context and not note:
                # Complete B-style raw decision is durable before memory changes generation.
                # Empty admission follows exactly the original request and model result.
                self.budget.charge('memory_actor')
                if self.memory_kind == 'experience':
                    context = dict(retrieved_past_experiences=self.memory_context,
                        memory_instruction='Past failure-recovery experiences of this agent on similar pages. Outcomes are learned assessments, not guaranteed. Reuse what worked, avoid what did not, and ground your action in the current page.')
                else:
                    context = dict(retrieved_training_examples=self.memory_context,
                        memory_instruction='Advisory training labels only; missing values/reflections are unknown. Ground your action in the current page.')
                memory_request=dict(request, advice=dict(request['advice'] or {}, **context))
                write_new(str(prefix)+'-memory-started.json', {'request':memory_request,'started_at':time.time()})
                result=await self.generate(memory_request)
                write_new(str(prefix)+'-memory-raw.json',result)
                self.memory_exposures+=1
                if not self.budget.available(0):
                    raise ValueError('Episode deadline reached before browser execution')
            completion, result = await self.read(prefix, request, result, output_format)
            refused = await self.finish_check(completion, messages, prefix) if self.finish_check and output_format else None
            if refused:
                note, offer = refused
                picked = await self.choose(str(prefix)+'-finish', messages, *offer) if offer else None
                if picked is not None:
                    completion = self.take_option(picked, output_format, 'The finish check reported that the task is not done yet.')
                    write_new(str(prefix)+'-parsed.json', {'status':'valid','recovery_option':picked,
                        'native_proposal':completion.model_dump(mode='json',exclude_none=True)})
                    self.validation_feedback = None
                    return ChatInvokeCompletion(completion=completion, usage=None, stop_reason='end_turn')
                if self.budget.available():
                    self.budget.charge('actor_finish')
                    again = await self.generate(dict(request, previous_proposal_rejection={'stage':'finish_check','reason':note['text']}))
                    write_new(str(prefix)+'-finish-raw.json', again)
                    completion, result = await self.read(str(prefix)+'-finish', request, again, output_format)
                    if completion.action and 'done' in completion.action[0].model_dump(exclude_none=True):
                        # It says "done" again. It must now pick a way to go on; only without one may it stop.
                        picked = await self.choose(str(prefix)+'-finish-again', messages, *offer, own=False) if offer else None
                        if picked is None:
                            self.finish_overrides += 1
                        else:
                            completion = self.take_option(picked, output_format, 'The finish check reported that the task is not done yet.')
            regenerated = False
            for attempt in range(self.guard_regenerations if self.guard and output_format else 0):
                reason = await self.guard(completion)
                if reason is None:
                    break
                self.guard_blocks += 1
                write_new(str(prefix)+f'-guard-{attempt}.json', {'blocked_proposal':completion.model_dump(mode='json',exclude_none=True),
                                                                 'reason':reason})
                if not self.budget.available():
                    break
                self.budget.charge('actor_guard')
                result = await self.generate(dict(request, previous_proposal_rejection={'stage':'recovery_guard','reason':reason}))
                write_new(str(prefix)+f'-guard-{attempt}-raw.json', result)
                completion, result = await self.read(str(prefix)+f'-guard-{attempt}', request, result, output_format)
                regenerated = True
            else:
                if self.guard and output_format and self.guard_regenerations and await self.guard(completion):
                    # Still the blocked action: let it run rather than turn it into a failure.
                    self.guard_overrides += 1
            if regenerated and self.finish_check:
                # The guard's retry may answer "done", which has not been checked yet.
                refused = await self.finish_check(completion, messages, str(prefix)+'-guard')
                if refused:
                    picked = await self.choose(str(prefix)+'-guard-finish', messages, *refused[1], own=False) if refused[1] else None
                    if picked is None:
                        self.finish_overrides += 1
                    else:
                        completion = self.take_option(picked, output_format, 'The finish check reported that the task is not done yet.')
            write_new(str(prefix)+'-parsed.json', {'status':'valid',
                'native_proposal':completion.model_dump(mode='json',exclude_none=True) if hasattr(completion,'model_dump') else completion})
            self.validation_feedback = None
            return ChatInvokeCompletion(completion=completion, usage=None,
                stop_reason='max_tokens' if result['limit_hit'] else 'end_turn')
        except Exception as exc:
            write_new(str(prefix)+'-error.json', {'error_type':type(exc).__name__, 'error':str(exc)})
            if not self.infrastructure_error:
                self.validation_feedback = {'stage':'structured_output_validation',
                    'proposal_id':prefix.name,'error_type':type(exc).__name__,
                    'reason':str(exc), 'rejected_response':locals().get('result',{}).get('raw_response')}
            raise
