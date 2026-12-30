"""WARD's actor on a vLLM server (OpenAI API), with the research prompts unchanged.

The research model worker (``model_worker.py``, op ``generate``) runs Qwen2.5-VL-7B in bitsandbytes
4-bit under HF ``generate``: 3.55 tokens/s, ~35-55 s per step on the lab GB10. This client sends the
*same* request to a vLLM server holding the same base weights (exact revision): the message list is
built exactly as ``model_worker.native_messages`` builds it (same contract text, rejection and recovery
note placement, plain requests for option choices), and decoding matches the evaluated settings
(greedy, repetition penalty 1.05, 512 new tokens, image 50,176-200,704 pixels as the checkpoint's
processor). The vLLM server must run with ``--chat-template-content-format openai`` so the Qwen chat
template sees the content parts as the HF processor does.

Product engineering, not an evaluated configuration: numerics differ from 4-bit NF4 (bf16/FP8), so
answers can differ; the benchmark (``scripts/webfarm_bench_actor.py``) measures agreement with the
recorded 4-bit answers.
"""
import json
import os
import time
import urllib.request

SAMPLING = {'temperature': 0.0, 'max_tokens': 512, 'repetition_penalty': 1.05, 'skip_special_tokens': True}


def native_messages(request):
    """Port of ``web_agent.eval.task2.model_worker.native_messages`` for an OpenAI chat API.

    Images stay inline data URLs (one content part each, in place); everything else is identical.
    """
    messages = []
    for message in request['messages']:
        role = message['role']
        if role not in ('system', 'user', 'assistant'):
            raise ValueError('Unsupported native message role')
        content = message.get('content')
        parts = [{'type': 'text', 'text': content}] if isinstance(content, str) else list(content or [])
        normalized = []
        for part in parts:
            if part['type'] == 'text':
                normalized.append({'type': 'text', 'text': part['text']})
            elif part['type'] == 'image_url':
                url = part['image_url']['url']
                if not url.startswith('data:image/') or ';base64,' not in url:
                    raise ValueError('Only inline local screenshots allowed')
                normalized.append({'type': 'image_url', 'image_url': {'url': url}})
            else:
                raise ValueError('Unsupported content part: ' + part['type'])
        if message.get('tool_calls'):
            normalized.append({'type': 'text', 'text': json.dumps({'tool_calls': message['tool_calls']})})
        messages.append({'role': role, 'content': normalized})
    if request.get('plain'):
        return messages
    contract = ('Return exactly one JSON object matching this response schema. No Markdown. Choose exactly one '
                'immediate action.\n' + json.dumps(request['output_schema']))
    messages.append({'role': 'user', 'content': [{'type': 'text', 'text': contract}]})
    rejection = request.get('previous_proposal_rejection')
    if rejection and rejection.get('stage') == 'recovery_guard':
        messages.append({'role': 'user', 'content': [{'type': 'text', 'text': 'PROPOSAL BLOCKED, NOT EXECUTED: ' + rejection['reason']}]})
    elif rejection:
        messages.append({'role': 'user', 'content': [{'type': 'text', 'text':
            'PREVIOUS PROPOSAL WAS NOT EXECUTED. Interface feedback:\n' + json.dumps(request['previous_proposal_rejection'])}]})
    advice = request.get('advice')
    if advice and advice.get('schema') == 'task2.recovery_note.v3':
        messages.append({'role': 'user', 'content': [{'type': 'text', 'text': advice['text']}]})
    elif advice:
        messages.append({'role': 'user', 'content': [{'type': 'text', 'text':
            'ADVISORY TRAINED ASSESSMENT (not evaluator truth):\n' + json.dumps(advice)}]})
    return messages


class VllmActor:
    def __init__(self, base_url=None, model=None, timeout=120):
        self.base_url = (base_url or os.environ.get('WEBFARM_ACTOR_URL', 'http://127.0.0.1:8001/v1')).rstrip('/')
        self.model = model or os.environ.get('WEBFARM_ACTOR_MODEL', 'ward-actor')
        self.timeout = timeout

    def _post(self, path, body):
        data = json.dumps(body).encode()
        req = urllib.request.Request(self.base_url + path, data=data, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            return json.loads(response.read())

    def healthy(self):
        try:
            with urllib.request.urlopen(self.base_url + '/models', timeout=5) as response:
                return any(m.get('id') == self.model for m in json.loads(response.read()).get('data', []))
        except Exception:
            return False

    def generate(self, request, *, max_tokens=None):
        """Same return shape as the model worker's ``generate`` (fields the loop reads, plus timing)."""
        body = dict(SAMPLING, model=self.model, messages=native_messages(request))
        if max_tokens:
            body['max_tokens'] = max_tokens
        started = time.monotonic()
        reply = self._post('/chat/completions', body)
        choice = reply['choices'][0]
        usage = reply.get('usage') or {}
        tokens = usage.get('completion_tokens')
        return {'raw_response': choice['message']['content'] or '', 'token_count': tokens,
                'limit_hit': choice.get('finish_reason') == 'length', 'model_calls': 1,
                'prompt_tokens': usage.get('prompt_tokens'), 'server_seconds': round(time.monotonic() - started, 3),
                'backend': f'vllm:{self.model}', 'weight_variant': 'base',
                'generation_config': dict(SAMPLING)}
