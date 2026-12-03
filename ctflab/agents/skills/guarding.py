"""Frame shared by the defensive specialists (Phase 6): the specialist decides where to be, the frame keeps
the ghost safe, coordinated and on its own side.

Shared by every defender:
- off my side (a crossing on a split maze): walk home first;
- an unscared ghost eats an adjacent visible invader (`opportunistic_kill`);
- scared: never end a move on or next to a visible invader (the walk avoids them; the capture rule
  `interception_step` does the same);
- `memory.defending[me]` names the invader I engage, so the teammate's helper takes the other one;
- `memory.notes[CONTAINED][me]` names the invader I contain (unscared, I see it and cover every exit it
  has), stamped with the ply and cleared whenever I do not; the raider does not turn back for it (Phase 6
  NOTES §3: a loitering invader otherwise ties the raider down at home);
- moves stay on my side (my side's graph); where my side is split, the full graph as the standard defender;
- unseen invaders are estimated by a version-stable belief medoid (`math.fsum`, ISSUES I-25).
A specialist supplies only `decide(sit) -> Order`: the cell to be at (my own cell = strategic waiting),
the invader it engages, and whether to close in with the trap-or-chase capture rule.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from ctflab.agents.skills.defense import opportunistic_kill
from ctflab.agents.skills.offense import retreat_step
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE, MazeGraph
from ctflab.maps.doors import Doors, Flows, side_analysis
from ctflab.tactics.interception import escape_lead, interception_step
from ctflab.tactics.navigation import bfs_path

MEDOID_CANDIDATES = 12  # most likely cells considered for the belief medoid
CONTAINED = "guarding.contained"  # blackboard note: defender index -> (invader, plies_left when written)
NOTE_PLIES = 4  # a containment note is valid for one round of moves


class Order(NamedTuple):
    target: Position  # where to be (my own cell: wait here)
    invader: Optional[int] = None  # the invader I engage (blackboard), if any
    close_in: bool = False  # capture it now with the trap-or-chase rule


class SpecialistDefender:
    """Safety, coordination and movement around a defensive specialist's decisions."""

    def __init__(self) -> None:
        self.rng = random.Random(0)
        self.moves = 0
        self.order: Optional[Order] = None

    def setup(self, rng: random.Random) -> None:
        self.rng = rng

    # --- identity hook --------------------------------------------------------------------------

    def decide(self, sit: Situation) -> Order:
        raise NotImplementedError

    # --- frame ----------------------------------------------------------------------------------

    def observe(self, sit: Situation) -> None:
        """Identity hook called every turn before anything else (e.g. to learn from what happened)."""

    def step(self, sit: Situation) -> Position:
        self.moves += 1
        me = sit.obs.index
        self.observe(sit)
        notes = contained_notes(sit)
        if not sit.at_home:
            sit.memory.defending.pop(me, None)
            notes.pop(me, None)
            return retreat_step(sit, sit.fields())
        kill = opportunistic_kill(sit)
        if kill is not None:
            notes.pop(me, None)
            return kill
        order = self.decide(sit)
        self.order = order
        if order.invader is None:
            sit.memory.defending.pop(me, None)
            notes.pop(me, None)
        else:
            sit.memory.defending[me] = order.invader
            if self.contains(sit, order.invader):
                notes[me] = (order.invader, sit.obs.plies_left)
            else:
                notes.pop(me, None)
        if order.close_in and order.invader is not None:
            return self.close_in(sit, order.invader)
        return self.walk(sit, order.target)

    def contains(self, sit: Situation, invader: int) -> bool:
        """I can eat it (not scared), I see it, and every exit it has (border, capsules) is closer to me."""
        cell = sit.enemy_position(invader)
        if cell is None or sit.obs.me.scared_timer > 0:
            return False
        graph = self.graph_for(sit, cell)
        return escape_lead(graph, sit.me, cell, self.exits(sit)) <= 0

    # --- helpers for specialists ----------------------------------------------------------------

    def home(self, sit: Situation) -> MazeGraph:
        return sit.data.home_graph(sit.is_red)

    def side(self, sit: Situation) -> Tuple[Doors, Flows]:
        """Doors and return flows of my side (static, cached per layout)."""
        return side_analysis(self.home(sit), sit.data.topology.home_border(sit.is_red))

    def estimate(self, sit: Situation, enemy: int) -> Position:
        """Exact cell when seen, else the belief medoid (ties broken identically on every Python)."""
        seen = sit.enemy_position(enemy)
        if seen is not None:
            return seen
        probs = sit.beliefs[enemy].probabilities
        likely = sorted(probs.items(), key=lambda item: (-item[1], item[0]))[:MEDOID_CANDIDATES]
        graph = sit.graph
        index = graph.index

        def expected(cell: Position) -> float:
            row = graph.distances_from(cell)
            return math.fsum(p * row[index[c]] for c, p in probs.items())

        return min((c for c, _ in likely), key=lambda c: (expected(c), c))

    def exits(self, sit: Situation) -> Tuple[Position, ...]:
        """Where an invader is safe: my home-border cells (stepping out) and our capsules."""
        return (*sit.data.topology.home_border(sit.is_red), *sorted(sit.obs.capsules_to_defend))

    def graph_for(self, sit: Situation, target: Position) -> MazeGraph:
        """My side's graph, or the full graph where my side does not connect me to `target`."""
        home = self.home(sit)
        if target in home.index and sit.me in home.index and home.distance(sit.me, target) < UNREACHABLE:
            return home
        return sit.graph

    def close_in(self, sit: Situation, invader: int) -> Position:
        """Shared capture rule (as the standard defender): keep a trap closed while closing in, else chase."""
        target = self.estimate(sit, invader)
        graph = self.graph_for(sit, target)
        return interception_step(graph, sit.me, target, self.exits(sit), scared=sit.obs.me.scared_timer > 0)

    def walk(self, sit: Situation, target: Position) -> Position:
        """Shortest walk to `target` on my side; while scared, around cells next to visible invaders."""
        if target == sit.me:
            return sit.me
        home = sit.home_distance
        avoid = self.danger_cells(sit)
        path = bfs_path(
            sit.graph,
            sit.me,
            [target],
            lambda cell, _step: home[cell] == 0 and sit.graph.cells[cell] not in avoid,
        )
        if path:
            return path[0]
        if avoid:  # boxed in while scared: the neighbour farthest from the invaders
            options = [c for c in (*sit.graph.neighbors_of(sit.me), sit.me) if home[sit.graph.index[c]] == 0]
            return max(options, key=lambda c: (self._gap(sit, c), c))
        path = bfs_path(sit.graph, sit.me, [target], lambda cell, _step: home[cell] == 0)
        if path:
            return path[0]
        # Not reachable on my side (e.g. a target across a split): the own-side move that gets closest.
        options = [c for c in (*sit.graph.neighbors_of(sit.me), sit.me) if home[sit.graph.index[c]] == 0]
        row = sit.graph.distances_from(target)
        return min(options, key=lambda c: (row[sit.graph.index[c]], c))

    def danger_cells(self, sit: Situation) -> Dict[Position, None]:
        """Cells on or next to a visible invader, while I am scared (it would eat me there)."""
        if sit.obs.me.scared_timer <= 0:
            return {}
        cells: Dict[Position, None] = {}
        for e in sit.invaders():
            seen = sit.enemy_position(e)
            if seen is not None:
                cells[seen] = None
                for n in sit.graph.neighbors_of(seen):
                    cells[n] = None
        return cells

    def _gap(self, sit: Situation, cell: Position) -> int:
        seen = [p for p in (sit.enemy_position(e) for e in sit.invaders()) if p is not None]
        return min((sit.graph.distance(cell, p) for p in seen), default=UNREACHABLE)

    def arrival_margin(self, sit: Situation, cell: Position, enemy_cell: Position) -> int:
        """Their moves to `cell` minus mine (>= 0: I am there no later)."""
        return sit.graph.distance(enemy_cell, cell) - self.graph_for(sit, cell).distance(sit.me, cell)


def food_weights(sit: Situation, capsule_weight: float = 3.0) -> Dict[Position, float]:
    """Value of what I defend: each pellet 1, each capsule `capsule_weight` (it scares the defense)."""
    weights = dict.fromkeys(sit.obs.food_to_defend, 1.0)
    for c in sit.obs.capsules_to_defend:
        weights[c] = weights.get(c, 0.0) + capsule_weight
    return weights


def flow_weights(flows: Flows, weights: Dict[Position, float], graph: MazeGraph) -> List[float]:
    """Per cell of `graph` (my side): value of the defended cells whose way home passes it."""
    totals = [0.0] * len(graph.cells)
    for cell, weight in sorted(weights.items()):
        for v, share in flows.share(cell).items():
            totals[v] += weight * share
    return totals


def nearest_cells(graph: MazeGraph, start: Position, cells: Sequence[Position], k: int) -> List[Position]:
    row = graph.distances_from(start)
    index = graph.index
    return sorted(cells, key=lambda c: (row[index[c]], c))[:k]


def pick_invader(sit: Situation, defender: SpecialistDefender) -> Optional[int]:
    """The invader to engage: not the one my teammate engages (when there are two), the one carrying
    most, then the one nearest to me."""
    invaders = sit.invaders()
    if not invaders:
        return None
    mate_target = sit.memory.defending.get(sit.mate) if sit.mate != sit.obs.index else None
    row = sit.graph.distances_from(sit.me)
    index = sit.graph.index

    def key(e: int) -> Tuple[int, int, int, int]:
        shared = int(e == mate_target and len(invaders) > 1)
        return (shared, -sit.obs.agents[e].num_carrying, row[index[defender.estimate(sit, e)]], e)

    return min(invaders, key=key)


def return_cut(
    sit: Situation, defender: SpecialistDefender, invader_cell: Position, min_share: float
) -> Optional[Position]:
    """Cell on the invader's ways home that I reach no later than it does: the largest share of its
    shortest return paths, then the one nearest to it (the tightest cut). None if I cannot get ahead."""
    home = defender.home(sit)
    if invader_cell not in home.index:
        return None
    _, flows = defender.side(sit)
    start = home.index[invader_cell]
    best: Optional[Tuple[float, int, Position]] = None
    for v, share in flows.share(invader_cell).items():
        if share < min_share:
            continue
        cell = home.cells[v]
        theirs = flows.dist[start] - flows.dist[v]  # it walks a shortest way home
        mine = defender.graph_for(sit, cell).distance(sit.me, cell)
        if mine > theirs:
            continue
        key = (-share, theirs, cell)
        if best is None or key < best:
            best = key
    return best[2] if best is not None else None


def contained_notes(sit: Situation) -> Dict[int, Tuple[int, int]]:
    """The team's containment notes: defender index -> (invader index, plies_left when written)."""
    notes = sit.memory.notes.get(CONTAINED)
    if not isinstance(notes, dict):
        notes = {}
        sit.memory.notes[CONTAINED] = notes
    return notes


def contained_invaders(sit: Situation) -> List[int]:
    """Invaders a teammate defender contains right now (notes from its last turn, at most one round old)."""
    fresh = []
    for i, note in contained_notes(sit).items():
        if i == sit.obs.index or not isinstance(note, tuple):
            continue
        invader, plies_left = note
        if plies_left - sit.obs.plies_left <= NOTE_PLIES and sit.obs.agents[invader].is_pacman:
            fresh.append(invader)
    return fresh


def protected_value(
    flows: Flows, weights: Dict[Position, float], graph: MazeGraph, share: float
) -> List[float]:
    """Per cell of my side: value of the defended cells a guard standing there protects (Flows.protectors).
    Against invaders that never take a worst-case risk, protection is denial: a pellet whose way home I can
    cut in time is not safe for them to take."""
    totals = [0.0] * len(graph.cells)
    for cell, weight in sorted(weights.items()):
        for v in flows.protectors(cell, share):
            totals[v] += weight
    return totals


def pressure_cut(
    sit: Situation, defender: SpecialistDefender, invader_cell: Position, min_share: float
) -> Optional[Position]:
    """When no cut can be reached first: the cell on the invader's ways home (share >= min_share) where I
    come closest to arriving first, then the largest share, then nearest to the invader. Standing between
    it and its way out shrinks its escape margin, so a worst-case-safe invader leaves or retreats deeper."""
    home = defender.home(sit)
    if invader_cell not in home.index:
        return None
    _, flows = defender.side(sit)
    start = home.index[invader_cell]
    best: Optional[Tuple[int, float, int, Position]] = None
    for v, share in flows.share(invader_cell).items():
        if share < min_share:
            continue
        cell = home.cells[v]
        theirs = flows.dist[start] - flows.dist[v]
        mine = defender.graph_for(sit, cell).distance(sit.me, cell)
        key = (mine - theirs, -share, theirs, cell)
        if best is None or key < best:
            best = key
    return best[3] if best is not None else None


class CapsuleGuard(SpecialistDefender):
    """Protect a selected capsule, closing a visible or believed CP3 raid before camping.

    The capsule itself has zero residual arrival time. When a raider threatens it, use the
    existing trap-or-chase interceptor with that capsule as the only protected exit.
    """

    def __init__(self, capsule: Position) -> None:
        super().__init__()
        self.capsule = capsule

    def exits(self, sit: Situation) -> Tuple[Position, ...]:
        return (self.capsule,)

    def decide(self, sit: Situation) -> Order:
        threats = [e for e in sit.invaders() if sit.graph.distance(self.estimate(sit, e), self.capsule) <= 6]
        if threats:
            enemy = min(threats, key=lambda e: (sit.graph.distance(self.estimate(sit, e), self.capsule), e))
            return Order(self.capsule, enemy, True)
        return Order(self.capsule)
