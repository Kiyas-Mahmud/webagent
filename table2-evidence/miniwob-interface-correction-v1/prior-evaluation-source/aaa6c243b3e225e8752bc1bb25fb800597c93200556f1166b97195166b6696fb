"""Frozen development planner v2; changes only the recovery planning prompt."""
from pathlib import Path
import hashlib,json
from web_agent.runtime.qwen2vl_pc01 import _UnadaptedBaseRuntime
from web_agent.runtime.recovery.controller import CallableRecoveryActionPlanner
from web_agent.runtime.action_parameters import concretize

def build_planner(*,base_action_predictor,provider,evidence_dir):
    root=Path(__file__).parent/'recovery-planner-v2'
    prompt=(root/'prompt.txt').read_text()
    assert hashlib.sha256(prompt.encode()).hexdigest()==json.loads((root/'manifest.json').read_text())['prompt_sha256']
    base=base_action_predictor.__self__
    class PlannerRuntime(_UnadaptedBaseRuntime):
        def _generate(self,*,prompt: str,task,observation,suffix):
            raw=super()._generate(prompt=self.recovery_prompt,task=task,observation=observation,suffix=suffix)
            self.calls+=1
            (Path(evidence_dir)/f'planner-response-{self.calls}.txt').write_text(raw)
            return raw
    runtime=PlannerRuntime(model=base.model,processor=base.processor,torch=base.torch)
    runtime.lock=base.lock;runtime.recovery_prompt=prompt;runtime.calls=0
    def propose(task,observation,recovery_decision,failed_action,rng):
        decision=runtime.predict_action(task,observation,rng)
        parameters=provider.resolve(task,observation,decision,rng=rng)
        return concretize(action_id=recovery_decision.decision_id+':proposal',decision=decision,parameters=parameters)
    return CallableRecoveryActionPlanner(planner_id='diagnostic-frozen-qwen-base-explicit-schema',planner_version='v2',callback=propose)
