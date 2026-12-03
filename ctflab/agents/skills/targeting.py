"""Target selection (TS1): candidate generation and features from one agent's legal view (ADR-0023 §13/§14).

Inputs are the `Situation` (the agent's `Observation`, the team's exact tracker over legal evidence and the
team blackboard) and the agent's own targeting memory. Nothing reads engine state or training-only state.

Candidates (`ctflab.learning.targets`): food = the nearest 30 pellets plus every pellet with a strict safe
arrival; the medoid of every food cluster; every capsule; every home-border cell twice (`entry_wait`,
`entry_press`); `bank` while carrying on the enemy side; a visible scared ghost reachable while scared
(`hunt`); one `intercept` per invader (seen or believed); the P12 and P11 guards' current cells (`guard`).
**Nothing is filtered for safety:** unsafe and contested candidates stay with their features. What is not
generated is counted in the log with the reason (an unreachable pellet; a pellet outside the nearest 30 that
has no safe arrival, unless it is the agent's current target, which is always kept; `bank` / `hunt` not
applicable). The teammate's identical food or cluster target stays
in the set (visible to attention) but is masked from selection, logged as `teammate_target`.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Tuple

from ctflab.agents.skills.defense import race_emergency
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position
from ctflab.learning import targets as T  # noqa: N812  (T.FOOD, T.KINDS, ...)
from ctflab.learning.targets import Candidate, CandidateSet, Key
from ctflab.maps import UNREACHABLE, MapData, MazeGraph
from ctflab.tactics.routing import food_clusters

INTENT_KEY = "targeting.intent"  # blackboard: agent index -> Intention
CLUSTER_SIZE = 5  # as P2
SCARED_TIME = 40  # engine constant (docs/game/mechanics.md)
LEAD_PROTECTION = 40  # own moves left within which a lead counts as protected (T1's closing rule)
UNSCARED = 4  # a ghost scared for at most this many more moves counts as dangerous (as R2's hunters)
CAP = 120  # distance written for "none / unreachable" (the schema caps at this value)
Clusters = Tuple[Tuple[Position, Tuple[Position, ...]], ...]


class Intention(NamedTuple):
    """What an agent decided on its last own move, readable by its teammate (shared intentions, §5)."""

    key: Key
    plies_left: int
    blocked: int  # consecutive own moves at home with an offensive target and no crossing
    position: Optional[Position] = None
    remaining: int = 1


class TargetMemory:
    """One agent's targeting memory (its own history; mutated only by its own agent)."""

    def __init__(self) -> None:
        self.current: Optional[Key] = None
        self.since_chosen = 0
        self.best_distance = UNREACHABLE  # closest distance to the current target since it was chosen
        self.no_progress = 0
        self.blocked = 0
        self.blocked_at: Dict[Position, int] = {}
        self.moves = 0
        self.defend_moves = 0
        self.last_crossing = 0
        self.last_offense = 0
        self.last_defense = 0
        self.was_home = True
        self._clusters: Tuple[FrozenSet[Position], Clusters] = (frozenset(), ())

    def observe(self, sit: Situation) -> None:
        """Bookkeeping at the start of a move (before the decision)."""
        self.moves += 1
        if self.was_home and not sit.at_home:
            self.last_crossing = self.moves
        self.was_home = sit.at_home
        if self.current is not None:
            distance = sit.graph.distance(sit.me, self.current.cell)
            if distance < self.best_distance:
                self.best_distance = distance
                self.no_progress = 0
            else:
                self.no_progress += 1

    def commit(self, sit: Situation, key: Optional[Key]) -> None:
        """Record the executed decision of this move."""
        if key != self.current:
            self.current = key
            self.since_chosen = 0
            self.best_distance = sit.graph.distance(sit.me, key.cell) if key is not None else UNREACHABLE
            self.no_progress = 0
        else:
            self.since_chosen += 1
        offensive = key is not None and key.kind in T.OFFENSIVE
        if key is not None and key.kind in (*T.DEFENSIVE, T.CAPSULE_GUARD):
            self.defend_moves += 1
            self.last_defense = self.moves
        if offensive:
            self.last_offense = self.moves
        if offensive and sit.at_home:
            self.blocked += 1
            self.blocked_at[sit.me] = self.blocked_at.get(sit.me, 0) + 1
        else:
            self.blocked = 0
            self.blocked_at.clear()

    def food_clusters(self, sit: Situation) -> Clusters:
        food = sit.obs.food_to_eat
        if self._clusters[0] != food:
            found = food_clusters(sit.graph, sorted(food), CLUSTER_SIZE)
            self._clusters = (food, tuple((c.medoid, tuple(sorted(c.members))) for c in found))
        return self._clusters[1]


class GenerationLog(NamedTuple):
    counts: Dict[str, int]  # generated candidates per kind
    rejected: Dict[str, int]  # reason -> number of possible targets not generated
    masked: Tuple[Tuple[Key, str], ...]


# (graph, side) -> distances. The entry keeps the graph object itself and is matched by identity: an id()
# key alone could be reused by another maze after the map cache evicted the first one (TS2a, I-79).
_border_cache: Dict[Tuple[int, bool], Tuple[MazeGraph, List[int]]] = {}


def border_distances(data: MapData, is_red: bool) -> List[int]:
    """Distance from every cell to the nearest own home-border cell (static, cached per maze and side)."""
    graph = data.graph
    key = (id(graph), is_red)
    entry = _border_cache.get(key)
    if entry is not None and entry[0] is graph:
        return entry[1]
    found = graph.bfs_distances(graph.index[b] for b in data.topology.home_border(is_red))
    if len(_border_cache) > 16:
        _border_cache.clear()
    _border_cache[key] = (graph, found)
    return found


def intentions(sit: Situation) -> Dict[int, Intention]:
    notes = sit.memory.notes.setdefault(INTENT_KEY, {})
    assert isinstance(notes, dict)
    return notes


class _Turn:
    """Per-move data shared by all candidates (rows, enemy estimates, strict fields)."""

    def __init__(self, sit: Situation, memory: TargetMemory) -> None:
        self.sit = sit
        graph = sit.graph
        index = graph.index
        self.index = index
        obs = sit.obs
        self.fields = sit.fields(1.0, 0)  # strict: the executor's only risk setting in TS1
        self.my_row = graph.distances_from(sit.me)
        mate_cell = obs.agents[sit.mate].position if sit.mate != obs.index else None
        self.mate_cell = mate_cell if mate_cell is not None else sit.me
        self.mate_row = graph.distances_from(self.mate_cell)
        self.border = border_distances(sit.data, sit.is_red)
        caps = [index[c] for c in obs.capsules_to_eat]
        self.capsule_row = graph.bfs_distances(caps) if caps else None
        self.estimates = {e: sit.estimate(e) for e in obs.opponents}
        self.enemy_rows = {e: graph.distances_from(c) for e, c in self.estimates.items()}
        self.ghosts = [e for e in obs.opponents if not obs.agents[e].is_pacman]
        self.unscared = [e for e in self.ghosts if obs.agents[e].scared_timer <= UNSCARED]
        self.seen_unscared = [e for e in self.unscared if obs.agents[e].position is not None]
        self.food = sorted(obs.food_to_eat)
        self.food_idx = [index[f] for f in self.food]
        self.clusters = memory.food_clusters(sit)
        self.cluster_of: Dict[Position, int] = {}
        self.cluster_span: List[int] = []
        self.cluster_size: List[int] = []
        for number, (_medoid, members) in enumerate(self.clusters):
            for f in members:
                self.cluster_of[f] = number
            self.cluster_size.append(len(members))
            self.cluster_span.append(max(graph.distance(a, b) for a in members for b in members))
        self.mate_intent = intentions(sit).get(sit.mate) if sit.mate != obs.index else None
        self.mate_key = self.mate_intent.key if self.mate_intent is not None else None
        self.mate_target_row = graph.distances_from(self.mate_key.cell) if self.mate_key is not None else None
        # engagement: is an opponent ghost (by estimate) closer to my teammate than to me?
        self.ghost_on_mate = {
            e: self.mate_row[index[self.estimates[e]]] < self.my_row[index[self.estimates[e]]]
            for e in self.ghosts
        }
        self._cell_cache: Dict[Position, Tuple[float, ...]] = {}

    def danger(self, cell: Position, radius: int) -> float:
        graph = self.sit.graph
        return min(
            1.0, sum(self.sit.beliefs[e].danger_probability(graph, cell, radius) for e in self.unscared)
        )

    def cell_values(self, cell: Position) -> Tuple[float, ...]:
        """(food within 3, within 6, on the way, danger 2, danger 4), cached per move: both entry kinds of a
        border cell share them."""
        found = self._cell_cache.get(cell)
        if found is None:
            found = (*_food_counts(self, cell), self.danger(cell, 2), self.danger(cell, 4))
            self._cell_cache[cell] = found
        return found


def _food_counts(turn: _Turn, cell: Position) -> Tuple[int, int, int]:
    """Pellets within 3 and 6 moves of the cell, and pellets on a near-shortest way to it (detour <= 2)."""
    row = turn.sit.graph.distances_from(cell)
    my_row = turn.my_row
    to_cell = my_row[turn.index[cell]]
    near3 = near6 = on_way = 0
    for f in turn.food_idx:
        d = row[f]
        if d <= 6:
            near6 += 1
            if d <= 3:
                near3 += 1
        if my_row[f] + d <= to_cell + 2:
            on_way += 1
    return near3, near6, on_way


def _candidate(turn: _Turn, memory: TargetMemory, key: Key, extra: Dict[str, float]) -> Candidate:
    sit, fields = turn.sit, turn.fields
    cell = key.cell
    i = turn.index[cell]
    raw = [0.0] * len(T.CANDIDATE)
    put = T.CANDIDATE_INDEX
    raw[put["kind_" + key.kind]] = 1.0
    if key == memory.current:
        raw[put["is_current"]] = 1.0
        raw[put["since_chosen"]] = memory.since_chosen
        raw[put["no_progress"]] = memory.no_progress
    raw[put["dist_me"]] = min(turn.my_row[i], CAP)
    raw[put["dist_mate"]] = min(turn.mate_row[i], CAP)
    raw[put["to_border"]] = min(turn.border[i], CAP)
    depth = sit.home_distance[i]
    raw[put["depth"]] = min(depth, CAP)
    raw[put["to_capsule"]] = min(turn.capsule_row[i], CAP) if turn.capsule_row is not None else CAP
    near3, near6, on_way, danger2, danger4 = turn.cell_values(cell)
    raw[put["food_3"]], raw[put["food_6"]], raw[put["food_on_way"]] = near3, near6, on_way
    arrival = fields.arrivals[i]
    safe = arrival < UNREACHABLE
    raw[put["safe"]] = float(safe)
    raw[put["arrival"]] = min(arrival, CAP)
    raw[put["escape_slack"]] = min(fields.deadlines[i] - arrival, 10) if safe else -10
    raw[put["danger_2"]] = danger2
    raw[put["danger_4"]] = danger4
    raw[put["danger_time"]] = min(fields.danger[i], 30)
    number = turn.cluster_of.get(cell)
    if number is not None:
        raw[put["cluster_size"]] = turn.cluster_size[number]
        raw[put["cluster_span"]] = min(turn.cluster_span[number], CAP)
    dists = [turn.enemy_rows[e][i] for e in sit.obs.opponents]
    raw[put["dist_enemy0"]] = min(dists[0], CAP)
    raw[put["dist_enemy1"]] = min(dists[1], CAP) if len(dists) > 1 else CAP
    raw[put["dist_nearest_enemy"]] = min(min(dists), CAP)
    raw[put["ghost_closer"]] = float(any(turn.enemy_rows[e][i] < turn.my_row[i] for e in turn.seen_unscared))
    raw[put["dist_mate_target"]] = CAP
    if turn.mate_key is not None and turn.mate_target_row is not None:
        raw[put["mate_target"]] = float(turn.mate_key.cell == cell and turn.mate_key.kind == key.kind)
        raw[put["dist_mate_target"]] = min(turn.mate_target_row[i], CAP)
        mate_cluster = turn.cluster_of.get(turn.mate_key.cell)
        raw[put["same_cluster_mate"]] = float(number is not None and number == mate_cluster)
    raw[put["crossing"]] = float(sit.at_home and depth > 0)
    raw[put["contested"]] = float(depth > 0 and not safe)
    raw[put["visible_defender"]] = CAP
    raw[put["believed_defender"]] = CAP
    for name, value in extra.items():
        raw[put[name]] = value
    return Candidate(key, T.normalise(T.CANDIDATE, raw))


def _entry_extra(turn: _Turn, memory: TargetMemory, cell: Position) -> Dict[str, float]:
    sit, index = turn.sit, turn.index
    i = index[cell]
    enemy_side = [n for n in sit.graph.neighbors_of(cell) if sit.home_distance[index[n]] > 0]
    exposure = min(max((turn.fields.danger[index[n]] for n in enemy_side), default=0), 30)
    visible = min((turn.enemy_rows[e][i] for e in turn.seen_unscared), default=CAP)
    believed = min(((turn.enemy_rows[e][i], e) for e in turn.ghosts), default=None)
    mate_key = turn.mate_key
    return {
        "exposure": exposure,
        "visible_defender": min(visible, CAP),
        "believed_defender": min(believed[0], CAP) if believed is not None else CAP,
        "blocked_here": memory.blocked_at.get(cell, 0),
        "mate_at_entry": float(turn.mate_row[i] <= 1),
        "mate_heading": float(mate_key is not None and mate_key.kind in T.ENTRIES and mate_key.cell == cell),
        "defender_on_mate": float(believed is not None and turn.ghost_on_mate[believed[1]]),
    }


def generate(
    sit: Situation, memory: TargetMemory, guard_cells: Sequence[Tuple[int, Position]]
) -> Tuple[CandidateSet, GenerationLog]:
    """All candidates for this agent's move (in generation order; `targets.canonical` orders them)."""
    turn = _Turn(sit, memory)
    obs, index = sit.obs, turn.index
    counts: Dict[str, int] = dict.fromkeys(T.KINDS, 0)
    rejected: Dict[str, int] = {}
    cands: List[Candidate] = []

    def add(key: Key, extra: Optional[Dict[str, float]] = None) -> None:
        cands.append(_candidate(turn, memory, key, extra or {}))
        counts[key.kind] += 1

    def reject(reason: str, n: int = 1) -> None:
        if n:
            rejected[reason] = rejected.get(reason, 0) + n

    reachable = sorted(
        (turn.my_row[i], f) for f, i in zip(turn.food, turn.food_idx) if turn.my_row[i] < UNREACHABLE
    )
    reject("food_unreachable", len(turn.food) - len(reachable))
    nearest = {f for _, f in reachable[: T.NEAREST_FOOD]}
    current = memory.current
    kept = (
        current.cell if current is not None and current.kind == T.FOOD else None
    )  # §4.1: always a candidate
    for _, f in reachable:
        if f in nearest or turn.fields.arrivals[index[f]] < UNREACHABLE:
            add(Key(T.FOOD, f))
        elif f == kept:
            add(Key(T.FOOD, f))
            rejected["food_kept_as_current"] = rejected.get("food_kept_as_current", 0) + 1
        else:
            reject("food_far_and_unsafe")
    for medoid, members in turn.clusters:
        if any(turn.my_row[index[f]] < UNREACHABLE for f in members):
            add(Key(T.CLUSTER, medoid))
        else:
            reject("cluster_unreachable")
    for c in sorted(obs.capsules_to_eat):
        if turn.my_row[index[c]] < UNREACHABLE:
            add(Key(T.CAPSULE, c), {"capsule_value": max(0, SCARED_TIME - turn.my_row[index[c]])})
        else:
            reject("capsule_unreachable")
    border = sit.data.topology.home_border(sit.is_red)
    for b in border:
        extra = _entry_extra(turn, memory, b)
        add(Key(T.ENTRY_WAIT, b), extra)
        add(Key(T.ENTRY_PRESS, b), extra)
    carrying = obs.me.num_carrying
    if carrying > 0 and not sit.at_home:
        bank = min(border, key=lambda b: (turn.my_row[index[b]], b))
        add(Key(T.BANK, bank), {"carrying": carrying})
    else:
        reject("bank_not_applicable")
    for e in obs.opponents:
        view = obs.agents[e]
        if view.position is None or view.is_pacman or view.scared_timer == 0:
            continue
        distance = turn.my_row[index[view.position]]
        if view.scared_timer > distance + 1:
            add(Key(T.HUNT, view.position, e), {"scared_left": view.scared_timer - distance})
        else:
            reject("hunt_out_of_reach")
    other_home = sit.data.topology.home_distance(not sit.is_red)
    for e in sit.invaders():
        cell = turn.estimates[e]
        extra = {
            "invader_carrying": obs.agents[e].num_carrying,
            "invader_seen": float(obs.agents[e].position is not None),
            "race_margin": other_home[index[cell]] - turn.my_row[index[cell]],
        }
        add(Key(T.INTERCEPT, cell, e), extra)
    for style, cell in guard_cells:
        add(Key(T.GUARD, cell, style))

    masked: List[Tuple[Key, str]] = []
    mask: List[bool] = []
    mate_key = turn.mate_key
    for cand in cands:
        same = mate_key is not None and cand.key.kind in (T.FOOD, T.CLUSTER) and cand.key == mate_key
        mask.append(not same)
        if same:
            masked.append((cand.key, "teammate_target"))
    cset = CandidateSet(
        context(sit, memory, turn), teammate(sit, turn), tuple(cands), tuple(mask), tuple(masked)
    )
    return cset, GenerationLog(counts, rejected, tuple(masked))


def context(sit: Situation, memory: TargetMemory, turn: _Turn) -> Tuple[float, ...]:
    obs = sit.obs
    raw = [0.0] * len(T.CONTEXT)
    put = T.CONTEXT_INDEX
    has_mate = sit.mate != obs.index
    mate_view = obs.agents[sit.mate]
    returned = sum(obs.agents[i].num_returned for i in obs.team)
    enemy_returned = sum(obs.agents[e].num_returned for e in obs.opponents)
    raw[put["score"]] = obs.score
    raw[put["moves_left"]] = sit.moves_left
    raw[put["food_to_eat"]] = len(obs.food_to_eat)
    raw[put["food_to_defend"]] = len(obs.food_to_defend)
    raw[put["to_win"]] = sit.memory.win_threshold - returned
    raw[put["to_lose"]] = sit.memory.win_threshold - enemy_returned
    raw[put["my_carrying"]] = obs.me.num_carrying
    raw[put["mate_carrying"]] = mate_view.num_carrying if has_mate else 0
    raw[put["my_scared"]] = obs.me.scared_timer
    raw[put["mate_scared"]] = mate_view.scared_timer if has_mate else 0
    invaders = sit.invaders()
    raw[put["invaders"]] = len(invaders)
    raw[put["invaders_seen"]] = sum(1 for e in invaders if obs.agents[e].position is not None)
    raw[put["invaders_carrying"]] = sum(obs.agents[e].num_carrying for e in invaders)
    graph = sit.graph
    home = sit.home_distance
    mass_home = 0.0
    spread = 0
    for k, e in enumerate(obs.opponents[:2]):
        belief = sit.beliefs[e]
        raw[put[f"enemy{k}_scared"]] = obs.agents[e].scared_timer
        raw[put[f"enemy{k}_dist_me"]] = min(belief.expected_distance(graph, sit.me), CAP)
        raw[put[f"enemy{k}_dist_mate"]] = min(belief.expected_distance(graph, turn.mate_cell), CAP)
        raw[put[f"enemy{k}_seen"]] = float(obs.agents[e].position is not None)
        mass_home += sum(p for c, p in belief.probabilities.items() if home[graph.index[c]] == 0)
        spread += belief.support_size
    raw[put["enemy_mass_home"]] = mass_home
    raw[put["enemy_spread"]] = spread
    raw[put["protect_lead"]] = float(obs.score > 0 and sit.moves_left <= LEAD_PROTECTION)
    raw[put["defend_share"]] = memory.defend_moves / max(1, memory.moves - 1)
    raw[put["since_crossing"]] = memory.moves - memory.last_crossing
    raw[put["since_offense"]] = memory.moves - memory.last_offense
    raw[put["since_defense"]] = memory.moves - memory.last_defense
    mate_blocked = turn.mate_intent.blocked if turn.mate_intent is not None else 0
    raw[put["my_blocked"]] = memory.blocked
    raw[put["mate_blocked"]] = mate_blocked
    raw[put["both_blocked"]] = float(memory.blocked > 0 and mate_blocked > 0)
    raw[put["at_home"]] = float(sit.at_home)
    raw[put["home_distance"]] = min(home[sit.my_index], CAP)
    raw[put["my_deadline"]] = min(turn.fields.deadlines[sit.my_index], 30)
    mate_i = graph.index[turn.mate_cell]
    raw[put["mate_at_home"]] = float(home[mate_i] == 0)
    raw[put["mate_home_distance"]] = min(home[mate_i], CAP)
    nearest = min(((turn.my_row[graph.index[turn.estimates[e]]], e) for e in turn.ghosts), default=None)
    raw[put["mate_engaged"]] = float(nearest is not None and turn.ghost_on_mate[nearest[1]])
    raw[put["race_emergency"]] = float(race_emergency(sit))
    raw[put["capsules_to_eat"]] = len(obs.capsules_to_eat)
    raw[put["capsules_to_defend"]] = len(obs.capsules_to_defend)
    raw[put["maze_size"]] = len(graph) / 10.0
    return T.normalise(T.CONTEXT, raw)


def teammate(sit: Situation, turn: _Turn) -> Tuple[float, ...]:
    raw = [0.0] * len(T.TEAMMATE)
    put = T.TEAMMATE_INDEX
    intent = turn.mate_intent
    raw[put["mate_present"]] = float(sit.mate != sit.obs.index)
    if intent is None:
        raw[put["mate_none"]] = 1.0
        for name in ("mate_target_dist_me", "mate_target_dist_mate", "mate_target_depth"):
            raw[put[name]] = CAP
        return T.normalise(T.TEAMMATE, raw)
    i = turn.index[intent.key.cell]
    raw[put["mate_kind_" + intent.key.kind]] = 1.0
    raw[put["mate_target_dist_me"]] = min(turn.my_row[i], CAP)
    raw[put["mate_target_dist_mate"]] = min(turn.mate_row[i], CAP)
    raw[put["mate_target_depth"]] = min(sit.home_distance[i], CAP)
    raw[put["mate_decision_age"]] = max(0, intent.plies_left - sit.obs.plies_left) / 4.0
    return T.normalise(T.TEAMMATE, raw)
