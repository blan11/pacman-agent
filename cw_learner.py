"""Use the frozen CW executor with the NG scorer."""
import hashlib
from pathlib import Path

SCARED_SHA = "7c44a95866d0ae5bf688a4a76a85da7cc9db88d4b38f5cd66cd18cbe83474770"
if hashlib.sha256((Path(__file__).parent / "cmdp_def/scared.py").read_bytes()).hexdigest() != SCARED_SHA:
    raise ValueError("bundled CW executor hash changed")

from cmdp_def.scared import ScaredTargetAgent
from ctflab.agents.base import TeamSpec
from ctflab.engine.team_factory import build_team
from ctflab.learning.ng_targets import expand_candidates, expand_attention

from learner_team import LearnerAgent, NET


class CWLearnerAgent(LearnerAgent, ScaredTargetAgent):
    def __init__(self, *, sample_seed):
        super().__init__(parity=False, sample_seed=sample_seed, scared_policy="survive_ambush")


import cw_tape


def dispatch(frozen_factory, frozen_net):
    """Keep the original v2 policy state during parity while scoring the v3 inputs."""
    network_type = type(frozen_net)
    original_scores = network_type.scores
    replay = False

    def scores(net, candidates):
        if net is frozen_net:
            if replay:
                return cw_tape.scores(candidates)
            inputs = expand_candidates(candidates, force_safe=True, zero=True)
            return original_scores(NET, inputs)
        return original_scores(net, candidates)

    def create_team(first_index, second_index, is_red, *, parity="false", sample_seed=None,
                    scared_policy="survive_ambush", inference_replay="off", capture_observations="false"):
        nonlocal replay
        if scared_policy != "survive_ambush" or parity not in ("true", "false"):
            raise ValueError("invalid CW bundle options")
        if inference_replay not in ("off", "plain", "torch") or inference_replay != "off" and parity != "true":
            raise ValueError("invalid inference replay mode")
        if capture_observations == "true":
            if parity != "true" or inference_replay != "off":
                raise ValueError("invalid fixture observation capture mode")
            from ctflab.engine import adapter
            original_observation = adapter.build_observation
            original_layout = adapter.layout_info_from

            def observe(*args):
                obs = original_observation(*args)
                cw_tape.observations.append(obs)
                return obs

            def layout(*args):
                value = original_layout(*args)
                cw_tape.layout = value
                return value

            adapter.build_observation = observe
            adapter.layout_info_from = layout
        if inference_replay != "off":
            from ctflab.agents.skills.target_agent import TargetAgent
            cw_tape.load()
            TargetAgent.selection_set = cw_tape.recorded_set
            replay = inference_replay == "torch"
        if parity == "true":
            config = frozen_net.config._replace(schema_version=3)
            if sample_seed is not None or NET.config != config or NET.weights != expand_attention(frozen_net.weights):
                raise ValueError("CW parity requires the exact warm start without sampling")
            network_type.scores = scores
            return frozen_factory(first_index, second_index, is_red, exit_hold=True, capture_commit=False,
                                  active_intercept="wh", scared_policy="survive_ambush")

        def member():
            return CWLearnerAgent(sample_seed=None if sample_seed is None else int(sample_seed))

        spec = TeamSpec("ng_l2", "NG learner with the frozen CW executor", (member, member))
        return build_team(spec, first_index, second_index, is_red)

    return create_team
