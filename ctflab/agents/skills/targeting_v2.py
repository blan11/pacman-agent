"""AI-1 append-only legal features and capsule options. No engine or evaluation inputs.

Separate from the frozen v1 generator (>500 lines): selecting v1 takes its original path.
Capsule slots are sorted by coordinate, padded at distance 120 (up to four per side).
Predictions are deterministic greedy paths through defended pellets under legal beliefs.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from ctflab.agents.skills.situation import Situation
from ctflab.agents.skills.targeting import (
    CAP,
    INTENT_KEY,
    GenerationLog,
    Intention,
    TargetMemory,
    border_distances,
    generate,
)
from ctflab.core.types import Position
from ctflab.learning import targets as T  # noqa: N812
from ctflab.learning.targets import Candidate, CandidateSet, Key


def fresh_intention(sit: Situation) -> Optional[Intention]:
    notes = sit.memory.notes.get(INTENT_KEY, {})
    intent = notes.get(sit.mate)
    if not isinstance(intent, Intention):
        return None
    age = intent.plies_left - sit.obs.plies_left
    view = sit.obs.agents[sit.mate]
    # A missing update or a discontinuous teleport invalidates the intention before B sees it.
    died = (
        intent.position is not None
        and view.position is not None
        and sit.graph.distance(intent.position, view.position) > (age + 3) // 4
    )
    if age < 0 or age > 4 or died:
        return None
    return intent


def generate_v2(
    sit: Situation, memory: TargetMemory, guards: List[Tuple[int, Position]]
) -> Tuple[CandidateSet, GenerationLog]:
    notes = sit.memory.notes.setdefault(INTENT_KEY, {})
    old = notes.get(sit.mate)
    intent = fresh_intention(sit)
    if intent is None:
        notes.pop(sit.mate, None)
    # v1 has no capsule kind column. Hide only that note while building its exact prefix.
    if intent is not None and intent.key.kind == T.CAPSULE_GUARD:
        notes.pop(sit.mate, None)
    base, log = generate(sit, memory, guards)
    if old is not None:
        notes[sit.mate] = old
    obs, graph = sit.obs, sit.graph
    mate = obs.agents[sit.mate].position or sit.me
    estimates = {e: sit.estimate(e) for e in obs.opponents}
    window = min((obs.agents[e].scared_timer for e in obs.opponents), default=0)
    border = border_distances(sit.data, sit.is_red)
    incoming = sum(
        p
        for e in obs.opponents
        for cell, p in sit.beliefs[e].probabilities.items()
        if border[graph.index[cell]] <= 4
    )
    engaged = float(
        intent is not None and intent.key.kind == T.INTERCEPT and intent.key.ref in sit.invaders()
    )
    returnable = sum(
        graph.distance(sit.me, f) + sit.home_distance[graph.index[f]] < window for f in obs.food_to_eat
    )
    context: List[float] = [float(window > 0), float(window), float(returnable), incoming, engaged]
    for caps in (obs.capsules_to_defend, obs.capsules_to_eat):
        ordered = sorted(caps)
        for j in range(4):
            if j >= len(ordered):
                context.extend([CAP] * 3)
            else:
                cap = ordered[j]
                enemy = min(sit.beliefs[e].expected_distance(graph, cap) for e in obs.opponents)
                context.extend([graph.distance(sit.me, cap), graph.distance(mate, cap), enemy])
    enemy_border = sit.data.topology.home_border(not sit.is_red)
    predictions = []
    for e in obs.opponents[:2]:
        predicted = []
        cell = estimates[e]
        food = set(obs.food_to_defend)
        for _ in range(3):
            target = min(food, key=lambda f: (graph.distance(cell, f), f)) if food else None
            if not obs.agents[e].is_pacman:
                target = None
            predicted.append(target)
            context.append(graph.distance(cell, target) if target is not None else CAP)
            if target is not None:
                cell = target
                food.remove(target)
        exit_cell = min(enemy_border, key=lambda b: (graph.distance(estimates[e], b), b))
        predicted.append(exit_cell if obs.agents[e].is_pacman else None)
        context.append(graph.distance(estimates[e], exit_cell) if obs.agents[e].is_pacman else CAP)
        predictions.append(predicted)
    for predicted in predictions:
        for predicted_cell in predicted:
            context.extend(predicted_cell if predicted_cell is not None else (0, 0))
    context.extend(float(obs.agents[e].is_pacman) for e in obs.opponents[:2])
    ctx = base.context + T.normalise(T.V2_CONTEXT[len(T.CONTEXT) :], context)
    target = intent.key.cell if intent is not None else None
    remaining = max(0, intent.remaining - (intent.plies_left - obs.plies_left) // 4) if intent else 0
    mate_extra = [
        float(intent is not None and intent.key.kind == T.CAPSULE_GUARD),
        float(target[0]) if target else 0,
        float(target[1]) if target else 0,
        float(remaining),
    ]
    teammate = base.teammate + T.normalise(T.V2_TEAMMATE[len(T.TEAMMATE) :], mate_extra)
    if intent is not None and intent.key.kind == T.CAPSULE_GUARD:
        values = list(teammate)
        values[T.TEAMMATE_INDEX["mate_none"]] = 0.0
        teammate = tuple(values)
    candidates = list(base.candidates)
    for cap in sorted(obs.capsules_to_defend):
        raw = [0.0] * len(T.CANDIDATE)
        for name, value in (
            ("dist_me", graph.distance(sit.me, cap)),
            ("dist_mate", graph.distance(mate, cap)),
        ):
            raw[T.CANDIDATE_INDEX[name]] = value
        raw[T.CANDIDATE_INDEX["is_current"]] = float(memory.current == Key(T.CAPSULE_GUARD, cap))
        candidates.append(Candidate(Key(T.CAPSULE_GUARD, cap), T.normalise(T.CANDIDATE, raw)))
    expanded = []
    for cand in candidates:
        key = cand.key
        cap_enemy = min(
            (sit.beliefs[e].expected_distance(graph, key.cell) for e in obs.opponents), default=CAP
        )
        extra = [
            float(key.kind == T.CAPSULE_GUARD),
            float(
                intent is not None
                and key.kind == T.INTERCEPT
                and intent.key.kind == T.INTERCEPT
                and key.ref == intent.key.ref
            ),
            graph.distance(target, key.cell) if target else CAP,
            cap_enemy - graph.distance(sit.me, key.cell),
            float(graph.distance(sit.me, key.cell) + sit.home_distance[graph.index[key.cell]] < window),
        ]
        expanded.append(
            Candidate(key, cand.features + T.normalise(T.V2_CANDIDATE[len(T.CANDIDATE) :], extra))
        )
    mask = base.mask + tuple(obs.me.scared_timer == 0 for _ in obs.capsules_to_defend)
    counts = dict(log.counts)
    counts[T.CAPSULE_GUARD] = len(obs.capsules_to_defend)
    masked = base.masked + tuple(
        (c.key, "scared_capsule_guard")
        for c in expanded
        if c.key.kind == T.CAPSULE_GUARD and obs.me.scared_timer > 0
    )
    return CandidateSet(ctx, teammate, tuple(expanded), mask, masked), log._replace(
        counts=counts, masked=masked
    )
