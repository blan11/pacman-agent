"""Deployment entry for a copied, hash-verified AI1 tree."""
from array import array
import base64
from itertools import chain
import json
import math
import random
import sys

try:
    import ng_model as model
except ModuleNotFoundError as error:
    if error.name != "ng_model":
        raise
    import model
from cmdp_def import DefensiveTargetAgent, Executor
from ctflab.agents.base import TeamSpec
from ctflab.agents.compositions import TARGET_GUARDS
from ctflab.agents.skills.offense import retreat_step
from ctflab.agents.skills.target_agent import WAIT_SLACK, Executed, NetScorer, _cluster_goal, _toward
from ctflab.agents.skills.targeting_v2 import fresh_intention
from ctflab.engine.team_factory import build_team
from ctflab.learning import targets as T
from ctflab.learning.ng_targets import RISK_MARGIN, context_features, expand_candidates
from ctflab.learning.target_net import net_from

NET = net_from(model)


class SchemaBridge:
    """Keep the original v2 generation and commitment machinery around the v3 network."""
    name = NET.name
    config = NET.config._replace(schema_version=2)

    @staticmethod
    def scores(cset):
        return NET.scores(cset)


class SamplingScorer(NetScorer):
    """Sample only scorer decisions; keep AI1's deterministic commitment holds."""

    def __init__(self, seed):
        super().__init__(SchemaBridge())
        self.rng = random.Random(seed)
        self.selection = None

    def scores(self, cset):
        scores = super().scores(cset)
        self.selection = None
        if self.agents[self.seat].held:
            return scores
        permitted = [i for i, legal in enumerate(cset.mask) if legal]
        peak = max(scores[i] for i in permitted)
        weights = [math.exp(scores[i] - peak) for i in permitted]
        choice = self.rng.choices(permitted, weights=weights, k=1)[0]
        self.selection = choice, scores[choice] - peak - math.log(math.fsum(weights))
        return [float(i == choice) for i in range(len(scores))]


class RiskExecutor(Executor):
    def run(self, sit, key, memory, risk=T.STRICT):
        level = getattr(key, "risk", "safe")
        if level == "safe":
            return super().run(sit, key, memory, risk)
        fields = sit.fields(1.0, RISK_MARGIN[level])
        if key.kind == T.BANK:
            return Executed(retreat_step(sit, fields), key)
        goal = _cluster_goal(sit, fields, key.cell, memory) if key.kind == T.CLUSTER else key.cell
        # The inherited survival floor and emergency shield still run after this step.
        return _toward(sit, fields, goal, WAIT_SLACK)._replace(key=key)


class LearnerAgent(DefensiveTargetAgent):
    def __init__(self, *, parity, sample_seed, **executor_options):
        scorer = (lambda: NetScorer(SchemaBridge())) if sample_seed is None else (
            lambda: SamplingScorer(sample_seed))
        super().__init__(scorer, TARGET_GUARDS, exit_hold=True,
                         capture_commit=False, active_intercept="wh", **executor_options)
        self.parity = parity
        self.collect = sample_seed is not None

    def setup(self, layout, observation, context):
        super().setup(layout, observation, context)
        self.initial_plies = observation.plies_left
        self.trace_context = context.blackboard.setdefault("ng.context", {})
        self.last_capsules = observation.capsules_to_eat
        self.enemy_window_start = None
        self.last_risk = "safe"
        if not self.parity:
            self.executor = RiskExecutor(self.executor.guards, self.executor.helper.mode,
                                         self.executor.helper.tables)

    def selection_set(self, sit, cset):
        if self.parity:
            return expand_candidates(cset, force_safe=True, zero=True)
        obs = sit.obs
        if self.last_capsules - obs.capsules_to_eat:
            self.enemy_window_start = obs.plies_left
        self.last_capsules = obs.capsules_to_eat
        timer = 0 if self.enemy_window_start is None else max(
            0, 40 - (self.enemy_window_start - obs.plies_left) // len(obs.agents))
        mate = fresh_intention(sit)
        expanded = expand_candidates(cset, context=context_features(sit, timer, self.initial_plies),
                                     teammate_kind=mate.key.kind if mate else None)
        current = T.CANDIDATE_INDEX["is_current"]
        return expanded._replace(candidates=tuple(
            candidate._replace(features=candidate.features[:current] + (0.0,) + candidate.features[current + 1:])
            if candidate.key.risk != self.last_risk and candidate.features[current] else candidate
            for candidate in expanded.candidates
        ))

    def _collect(self, sit, cset, proposed):
        obs = sit.obs
        mate_context = self.trace_context.get(sit.mate)
        self.trace_context[obs.index] = cset.context
        chosen = self.scorer.selection
        if chosen is not None and cset.candidates[chosen[0]].key != proposed:
            raise RuntimeError("registered sample was not executed as the scorer proposal")
        if chosen is None:
            decision = None
        else:
            decision = dict(choice=chosen[0], logp=chosen[1], context=cset.context,
                            teammate=cset.teammate, mate_context=mate_context,
                            seat=obs.team.index(obs.index), mask=cset.mask,
                            candidates=[c.features for c in cset.candidates])
        if decision is not None and sys.version_info[:2] == (3, 13):
            # L3 TRAIN uses exact doubles. Keep float parsing out of the driver threads.
            packed = array("d", chain.from_iterable(decision.pop("candidates")))
            if sys.byteorder != "little":
                packed.byteswap()
            decision["candidate_f64le"] = base64.b64encode(packed).decode("ascii")
        move = dict(decision=decision, score=obs.score,
                    conceded=sum(obs.agents[index].num_returned for index in obs.opponents),
                    carrying=obs.me.num_carrying, position=obs.me.position, seat=obs.index)
        cw = getattr(self, "cw_decision", None)
        if cw:
            move.update(cw_action=cw["cw_action"], cw_ai1_action=cw["cw_ai1_action"])
        with open("learner-trajectory.jsonl", "a", encoding="utf-8") as stream:
            stream.write(json.dumps(move, separators=(",", ":"), allow_nan=False) + "\n")
        self.scorer.selection = None

    def _finish(self, sit, cset, log, proposed, done):
        if self.collect:
            self._collect(sit, cset, proposed)
        if self.parity:
            return super()._finish(sit, cset, log, proposed, done)
        risk_key = done.key
        self.last_risk = getattr(risk_key, "risk", "safe")
        plain = T.Key(risk_key.kind, risk_key.cell, risk_key.ref) if risk_key is not None else None
        super()._finish(sit, cset, log, proposed, done._replace(key=plain))
        inputs, record = self.last
        self.last = inputs, record._replace(executed=risk_key)


def create_team(first_index, second_index, is_red, *, parity="false", sample_seed=None):
    if parity not in ("true", "false"):
        raise ValueError("invalid parity setting")

    def member():
        return LearnerAgent(parity=parity == "true", sample_seed=None if sample_seed is None else int(sample_seed))

    spec = TeamSpec("ng_l2", "NG learner", (member, member))
    return build_team(spec, first_index, second_index, is_red)
