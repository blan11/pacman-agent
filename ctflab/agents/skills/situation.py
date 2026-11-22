"""Per-turn view of one agent, plus the team memory shared through the TeamContext blackboard.

`Situation` is built once per `act`: it updates the team's shared tracker (ADR-0010: one ExactTracker
per team, updated on every own turn) and caches derived data (beliefs, safety fields) so the offense
and defense skills never recompute them within a turn.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from ctflab.agents.base import TeamContext
from ctflab.core.observation import Observation
from ctflab.core.types import STOP, Action, Position
from ctflab.maps import MapData
from ctflab.perception import EnemyBelief, ExactTracker, OpponentTracker
from ctflab.tactics.navigation import action_between
from ctflab.tactics.safety import danger_times, escape_deadlines, own_moves_left, safe_arrivals

_MEMORY_KEY = "ctflab.team_memory"
# Moves of slack kept between the escape horizon and the true end of the game (turn-order rounding).
_HORIZON_SLACK = 1


class TeamMemory:
    """Shared, mutable state of one team in one game (lives in TeamContext.blackboard)."""

    def __init__(self, tracker: OpponentTracker, total_food: int) -> None:
        self.tracker = tracker
        self.win_threshold = total_food // 2 - 2  # returned pellets that end the game (engine rule)
        self.claims: Dict[int, Position] = {}  # agent index -> food/cell it is heading for
        self.defending: Dict[int, int] = {}  # agent index -> invader index it is chasing
        self.defender: Optional[int] = None  # agent assigned to situational defense (team-specific)
        self.notes: Dict[str, Any] = {}  # other team-specific coordination state


def team_memory(context: TeamContext, data: MapData, observation: Observation) -> TeamMemory:
    """The team's memory, created by whichever agent is set up first."""
    memory = context.blackboard.get(_MEMORY_KEY)
    if memory is None:
        memory = TeamMemory(ExactTracker(data, observation), total_food(observation))
        context.blackboard[_MEMORY_KEY] = memory
    assert isinstance(memory, TeamMemory)
    return memory


def total_food(observation: Observation) -> int:
    """All pellets on the board at setup (the win threshold is half of this minus 2)."""
    return len(observation.food_to_eat) + len(observation.food_to_defend)


class Fields:
    """Safety fields for one risk setting (see ctflab.tactics.safety)."""

    __slots__ = ("arrivals", "danger", "deadlines")

    def __init__(self, danger: List[int], arrivals: List[int], deadlines: List[int]) -> None:
        self.danger = danger
        self.arrivals = arrivals
        self.deadlines = deadlines


class Situation:
    def __init__(self, data: MapData, observation: Observation, memory: TeamMemory) -> None:
        memory.tracker.update(observation)
        self.data = data
        self.graph = data.graph
        self.obs = observation
        self.memory = memory
        self.me = observation.position
        self.my_index = data.graph.index[self.me]
        self.is_red = observation.is_red
        self.home_distance = data.topology.home_distance(observation.is_red)
        self.at_home = self.home_distance[self.my_index] == 0
        self.moves_left = own_moves_left(observation.plies_left)
        self.mate = observation.teammate_indices[0] if observation.teammate_indices else observation.index
        self.beliefs: Dict[int, EnemyBelief] = {e: memory.tracker.belief(e) for e in observation.opponents}
        self._fields: Dict[Tuple[float, int], Fields] = {}

    # --- opponents ---------------------------------------------------------------------------

    def enemy_position(self, enemy: int) -> Optional[Position]:
        return self.obs.agents[enemy].position

    def invaders(self) -> List[int]:
        """Opponents currently on my side as Pac-Men (the flag is public even when unseen)."""
        return [e for e in self.obs.opponents if self.obs.agents[e].is_pacman]

    def estimate(self, enemy: int) -> Position:
        """Exact position when seen, else the belief medoid (minimises expected distance)."""
        seen = self.enemy_position(enemy)
        return seen if seen is not None else self.beliefs[enemy].intercept_point(self.graph)

    def possible_cells(self, enemy: int, mass: float = 1.0) -> Sequence[Position]:
        """Cells the opponent may occupy: its position when seen, else the most likely cells of its
        belief covering `mass` of the probability (1.0 = the full support, i.e. the worst case)."""
        seen = self.enemy_position(enemy)
        if seen is not None:
            return (seen,)
        probabilities = self.beliefs[enemy].probabilities
        if mass >= 1.0:
            return tuple(probabilities)
        ranked = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))
        cells: List[Position] = []
        total = 0.0
        for cell, p in ranked:
            cells.append(cell)
            total += p
            if total >= mass:
                break
        return cells

    # --- safety fields -----------------------------------------------------------------------

    def fields(self, mass: float = 1.0, margin: int = 0) -> Fields:
        """Danger times, escape deadlines (capsules count as escapes) and escapable arrivals.

        `arrivals` are shortest routes on which every cell is entered at a move k <= its deadline, so
        I could still get home from anywhere along them (the stepwise survival invariant).
        """
        key = (mass, margin)
        cached = self._fields.get(key)
        if cached is None:
            enemies = self.obs.opponents
            danger = danger_times(
                self.data,
                self.is_red,
                [self.possible_cells(e, mass) for e in enemies],
                [self.obs.agents[e].scared_timer for e in enemies],
            )
            horizon = self.moves_left - 1 - _HORIZON_SLACK
            deadlines = escape_deadlines(
                self.data, self.is_red, danger, horizon, self.obs.capsules_to_eat, margin
            )
            arrivals = safe_arrivals(self.graph, self.me, [d + 1 for d in deadlines])  # k <= deadline
            cached = Fields(danger, arrivals, deadlines)
            self._fields[key] = cached
        return cached

    # --- actions -----------------------------------------------------------------------------

    def action_to(self, cell: Position) -> Action:
        """Action reaching the adjacent `cell` (or STOP); falls back to a legal move if needed."""
        action = action_between(self.me, cell)
        if action in self.obs.legal_actions:
            return action
        return STOP if STOP in self.obs.legal_actions else self.obs.legal_actions[0]
