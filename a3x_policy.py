"""Optional selection masks layered over the frozen CW policy."""
from __future__ import annotations

import a3x_rules as R
from cw_learner import CWLearnerAgent
from ctflab.agents.skills.defense import race_emergency
from ctflab.agents.skills.target_agent import FLOOR, SHIELD
from ctflab.learning import targets as T

DEFENSE = frozenset((T.GUARD, T.INTERCEPT, T.CAPSULE_GUARD))


def restrict(cset, permitted):
    mask = tuple(legal and permitted(candidate.key)
                 for candidate, legal in zip(cset.candidates, cset.mask))
    return cset._replace(mask=mask) if any(mask) else None


def territory(sit):
    top = sit.data.topology
    return top.red_cells if sit.is_red else top.blue_cells


def offensive_path(sit, index, commitment=None):
    obs, graph = sit.obs, sit.graph
    view = obs.agents[index]
    home = territory(sit)
    me = view.position
    if not view.is_pacman or not obs.capsules_to_eat:
        return None
    if obs.score > 0 and obs.plies_left <= R.LATE_PLIES and not view.num_carrying:
        return None
    if not commitment and not any(
        not obs.agents[e].is_pacman and obs.agents[e].scared_timer == 0
        and obs.agents[e].position is not None
        and graph.distance(me, obs.agents[e].position) <= R.CO_THREAT for e in obs.opponents
    ):
        return None
    if all(obs.agents[e].scared_timer >= R.CO_ALREADY_SCARED for e in obs.opponents):
        return None
    offset = (index - obs.index) % len(obs.agents)
    remaining = max(0, obs.plies_left - offset)
    moves = (remaining + len(obs.agents) - 1) // len(obs.agents)
    goals = {
        cell for cell in obs.capsules_to_eat
        if (commitment is None or cell == commitment)
        and graph.distance(me, cell) <= R.CO_RADIUS
        and sit.home_distance[graph.index[cell]] <= R.SCARED_TIME - R.CO_ESCAPE_MARGIN
    }
    if not goals:
        return None
    paths = R.safe_paths(graph, home, obs, me, goals, min(R.CO_RADIUS, moves), obs.capsules_to_eat, index)
    if view.num_carrying and paths:
        limit = max(map(len, paths.values()))
        border = sit.data.topology.home_border(sit.is_red)
        bank = R.safe_paths(graph, home, obs, me, set(border), limit, obs.capsules_to_eat, index)
        if bank:
            bank_length = min(map(len, bank.values()))
            paths = {cell: path for cell, path in paths.items() if len(path) < bank_length}
    return min(
        (path for cell, path in paths.items() if len(path) + sit.home_distance[graph.index[cell]] <= moves),
        default=None, key=lambda path: (len(path), path),
    )


def recall_mask(sit, cset, history, exclude):
    obs, n = sit.obs, len(sit.obs.agents)
    minimum = R.D_LATE_CARRY_MIN if obs.score > 0 and obs.plies_left <= R.LATE_PLIES else R.D_CARRY_MIN
    loaded = {i for i in obs.opponents if obs.agents[i].is_pacman and obs.agents[i].num_carrying >= minimum}
    if history.recall is not None:
        seat, invader, started = history.recall
        if invader not in loaded or obs.agents[seat].scared_timer or started - obs.plies_left >= n * R.D_COMMIT_MAX:
            history.recall = None
            history.cooldown[seat] = obs.plies_left - n * R.D_COOLDOWN
    if history.recall is None and loaded and all(
        obs.agents[i].is_pacman and not obs.agents[i].scared_timer for i in obs.team
    ):
        eligible = [i for i in obs.team if i not in exclude and
                    obs.plies_left <= history.cooldown.get(i, obs.plies_left)]
        for invader in sorted(loaded, key=lambda i: (-obs.agents[i].num_carrying, i)):
            location = history.locate(obs, invader, R.D_FOOD_AGE)
            if location is None:
                continue
            seat = R.recalled_seat(sit.graph, sit.data.topology, obs, *location, eligible)
            if seat == obs.index:
                mask = return_mask(sit, cset)
                if mask is not None:
                    history.recall = (seat, invader, obs.plies_left)
                return mask
            if seat is not None:
                return None
    if history.recall is None or history.recall[0] != obs.index:
        return None
    if sit.at_home:
        return restrict(cset, lambda k: k.kind in DEFENSE)
    return return_mask(sit, cset)


def return_mask(sit, cset):
    return restrict(cset, lambda k: k.kind == T.BANK or
                    (k.kind == T.INTERCEPT and k.ref in sit.invaders()) or
                    k.kind == T.ENTRY_WAIT and k.cell in territory(sit))


def guard_mask(sit, cset, history, policy):
    obs, graph = sit.obs, sit.graph
    if not sit.at_home or obs.me.scared_timer:
        policy.guard = None
        return None
    home = territory(sit)
    targets = {c.key.cell for c, legal in zip(cset.candidates, cset.mask)
               if legal and c.key.kind == T.GUARD and c.key.cell in home
               and c.key.cell not in obs.capsules_to_defend}
    threats, choices = set(), []
    for i in obs.opponents:
        location = history.locate(obs, i, R.CH_FOOD_AGE)
        if location is None:
            continue
        threat, _ = location
        for cap in obs.capsules_to_defend:
            distance = graph.distance(threat, cap)
            if distance > R.CH_RADIUS:
                continue
            threats.add(cap)
            for cell in targets:
                theirs = graph.distance(threat, cell)
                ours = graph.distance(sit.me, cell)
                if theirs + graph.distance(cell, cap) == distance and ours + R.CH_MARGIN <= theirs:
                    choices.append((distance, ours, cap, cell))
    if policy.guard:
        cap, target, started, seen = policy.guard
        if cap not in obs.capsules_to_defend or policy.turn - started >= R.CH_COMMIT_MAX:
            policy.guard = None
            policy.guard_capped = cap
        elif cap not in threats and policy.turn - seen < R.CH_QUIET:
            held = restrict(cset, lambda k: k.kind == T.GUARD and k.cell == target)
            if held is not None:
                return held
        elif cap in threats:
            policy.guard = (cap, target, started, policy.turn)
            choices = [item for item in choices if item[2] == cap]
        else:
            policy.guard = None
    if policy.guard_capped not in threats:
        policy.guard_capped = None
    selected = min((item for item in choices if item[2] != policy.guard_capped), default=None)
    if selected is None:
        return None
    _, _, cap, target = selected
    started = policy.guard[2] if policy.guard else policy.turn
    policy.guard = (cap, target, started, policy.turn)
    return restrict(cset, lambda k: k.kind == T.GUARD and k.cell == target)


def arbitrate(sit, cset, policy):
    obs = sit.obs
    history = policy.history
    enables = policy.mechanisms
    if enables:
        history.update(obs)
    if race_emergency(sit):
        return cset, None, "race"
    path, co = None, None
    if "CO" in enables:
        if policy.capsule not in obs.capsules_to_eat or sit.at_home:
            policy.capsule, policy.failures = None, 0
        path = offensive_path(sit, obs.index, policy.capsule)
        if path:
            co = restrict(cset, lambda k: k.kind == T.CAPSULE and k.cell == path[-1])
        if co is not None:
            policy.capsule, policy.failures = path[-1], 0
            history.capsules[obs.index] = policy.capsule
            return co, path, "CO"
        if policy.capsule is not None:
            policy.failures += 1
            if policy.failures >= R.CO_FAILURES:
                policy.capsule, policy.failures = None, 0
        history.capsules[obs.index] = policy.capsule
    recall = None
    if "D" in enables:
        exclude = set()
        both_offside = all(obs.agents[i].is_pacman and not obs.agents[i].scared_timer for i in obs.team)
        minimum = R.D_LATE_CARRY_MIN if obs.score > 0 and obs.plies_left <= R.LATE_PLIES else R.D_CARRY_MIN
        loaded = any(obs.agents[i].is_pacman and obs.agents[i].num_carrying >= minimum
                     for i in obs.opponents)
        if ("CO" in enables and both_offside and loaded and history.recall is None
                and offensive_path(sit, sit.mate, history.capsules.get(sit.mate))):
            exclude.add(sit.mate)
        recall = recall_mask(sit, cset, history, exclude)
    if "CH" in enables:
        guard = guard_mask(sit, cset, history, policy)
        if guard is not None:
            return guard, None, "CH"
    if recall is not None:
        return recall, None, "D"
    if "D" in enables and exclude:
        return cset, None, "D_deferred"
    return cset, None, "parent"


class A3XPolicy(CWLearnerAgent):
    def __init__(self, mechanisms):
        super().__init__(sample_seed=None)
        self.mechanisms = mechanisms

    def setup(self, layout, observation, context):
        super().setup(layout, observation, context)
        self.history = context.blackboard.setdefault("a3x.history", R.History(observation))
        self.turn = self.failures = 0
        self.guard = self.guard_capped = self.capsule = self.verified_path = None

    def selection_set(self, sit, cset):
        self.turn += 1
        parent = super().selection_set(sit, cset)
        selected, self.verified_path, _ = arbitrate(sit, parent, self)
        return selected

    def _execute(self, sit, proposed):
        done = super()._execute(sit, proposed)
        path = self.verified_path
        if (path and proposed is not None and proposed.kind == T.CAPSULE
                and proposed.cell == path[-1] and done.override in (FLOOR, SHIELD)
                and self.cw_decision["cw_action"] == "none"):
            proposal = self.executor.run(sit, proposed, self.memory)
            if proposal.cell == path[0]:
                return proposal
        return done
