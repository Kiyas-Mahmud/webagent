"""Diagnostic binding: frozen unadapted base proposes one post-failure action.

PC-01 retains diagnosis/strategy selection. No prompt/model change, retries,
scripted targets, or evaluator inputs. E2/E3 must share this exact binding.
This is a development planner choice, not a registered campaign approval.
"""
from web_agent.runtime.recovery.controller import CallableRecoveryActionPlanner
from web_agent.runtime.action_parameters import concretize

def build_planner(*, base_action_predictor, provider):
    def propose(task, observation, recovery_decision, failed_action, rng):
        # The selected recovery strategy controls entry through the controller.
        # Generate from the actual current causal observation, with the existing
        # frozen E0 prompt/parser. Do not alter the goal or fabricate URL hints.
        decision = base_action_predictor(task, observation, rng)
        parameters = provider.resolve(task, observation, decision, rng=rng)
        return concretize(
            action_id=recovery_decision.decision_id + ':proposal',
            decision=decision,
            parameters=parameters,
        )
    return CallableRecoveryActionPlanner(
        planner_id='diagnostic-frozen-qwen-base-current-observation',
        planner_version='v1',
        callback=propose,
    )
