"""Append-only NG feature encoding and AI1 warm-start transforms."""
from typing import NamedTuple

from ctflab.learning import targets as T

RISK_KINDS = frozenset((T.FOOD, T.BANK, T.CLUSTER))
RISK_MARGIN = {"safe": 0, "normal": -1, "bold": -2}


class RiskKey(NamedTuple):
    kind: str
    cell: tuple
    ref: int
    risk: str = "safe"

    def order(self):
        return (*T.Key(self.kind, self.cell, self.ref).order(), T.V3_RISK.index(self.risk))


def expand_attention(weights):
    """Preserve all v2 attention parameters and initialise new encoder columns to zero."""
    out = dict(weights)
    for prefix, before, after in zip(("cand", "ctx", "mate"), T.columns(2), T.columns(3)):
        key = prefix + ".0.w"
        rows = weights[key]
        if any(len(row) != len(before) for row in rows):
            raise ValueError("expected the v2 attention encoder")
        out[key] = tuple(tuple(row) + (0.0,) * (len(after) - len(before)) for row in rows)
    return out


def context_features(sit, enemy_timer, initial_plies):
    """Use only the current observation and a timer tracked across public capsule changes."""
    obs = sit.obs
    if initial_plies <= 0 or not 0 <= obs.plies_left <= initial_plies:
        raise ValueError("invalid match clock")
    own, mate = obs.me, obs.agents[sit.mate]
    ghosts = [agent.position for agent in (own, mate)
              if agent.position is not None and not agent.is_pacman and agent.scared_timer == 0]
    invaders = [obs.agents[index] for index in sit.invaders()]
    seen = [agent.position for agent in invaders if agent.position is not None]
    home_graph = sit.data.home_graph(sit.is_red)
    race = min((min(home_graph.distance(ghost, capsule) for ghost in ghosts)
                - home_graph.distance(invader, capsule)
                for capsule in sorted(obs.capsules_to_defend) for invader in seen if ghosts), default=0)
    return T.normalise(T.V3_CONTEXT_EXTRA, (
        own.scared_timer, mate.scared_timer, enemy_timer, len(seen), len(invaders) == 2, race,
        enemy_timer, max(own.scared_timer, mate.scared_timer), obs.score * obs.plies_left / initial_plies,
    ))


def expand_candidates(cset, *, context=(), teammate_kind=None, force_safe=False, zero=False):
    """Build the v3 network inputs while preserving v2 candidates in parity mode."""
    if len(cset.context) != len(T.V2_CONTEXT) or len(cset.teammate) != len(T.V2_TEAMMATE):
        raise ValueError("expected a v2 candidate set")
    if zero:
        context = (0.0,) * len(T.V3_CONTEXT_EXTRA)
    if len(context) != len(T.V3_CONTEXT_EXTRA):
        raise ValueError("incorrect v3 context width")
    mate = tuple(float(not zero and teammate_kind == kind) for kind in T.V2_KINDS)
    options = []
    mask = []
    for candidate, legal in zip(cset.candidates, cset.mask):
        if len(candidate.features) != len(T.V2_CANDIDATE):
            raise ValueError("expected v2 candidate features")
        risks = T.V3_RISK if not force_safe and candidate.key.kind in RISK_KINDS else ("safe",)
        for risk in risks:
            # Keep the original three-field key on the forced-safe path for the frozen agent.
            key = candidate.key if force_safe else RiskKey(*candidate.key, risk)
            features = tuple(float(not zero and risk == value) for value in T.V3_RISK)
            options.append(T.Candidate(key, candidate.features + features))
            mask.append(legal)
    return cset._replace(context=cset.context + tuple(context), teammate=cset.teammate + mate,
                         candidates=tuple(options), mask=tuple(mask))
