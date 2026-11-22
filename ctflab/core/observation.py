"""The observation boundary: everything a policy is allowed to know.

Policies never see the engine's GameState. The engine adapter converts the
engine-provided observation into these immutable objects (docs/architecture/observation-contract.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Optional, Tuple

from ctflab.core.types import Action, Position


@dataclass(frozen=True)
class LayoutInfo:
    """Static facts about the maze; identical for all agents during a game."""

    name: str
    width: int
    height: int
    walls: FrozenSet[Position]

    def is_red_side(self, position: Position) -> bool:
        return position[0] < self.width // 2


@dataclass(frozen=True)
class AgentView:
    """What the observing agent knows about one agent (itself, its teammate or an opponent)."""

    index: int
    is_red: bool
    start_position: Position
    position: Optional[Position]  # None when an opponent is out of team sight range
    is_pacman: bool
    scared_timer: int
    num_carrying: int
    num_returned: int
    noisy_distance: Optional[int]  # engine sonar reading; None before the first move


@dataclass(frozen=True)
class Observation:
    """One agent's view of the game at the moment it must act."""

    index: int
    is_red: bool
    team: Tuple[int, ...]
    opponents: Tuple[int, ...]
    agents: Tuple[AgentView, ...]  # indexed by agent index
    food_to_eat: FrozenSet[Position]
    food_to_defend: FrozenSet[Position]
    capsules_to_eat: FrozenSet[Position]
    capsules_to_defend: FrozenSet[Position]
    score: int  # from this team's perspective (positive = winning)
    plies_left: int  # moves left for all four agents together
    legal_actions: Tuple[Action, ...]

    @property
    def me(self) -> AgentView:
        return self.agents[self.index]

    @property
    def position(self) -> Position:
        position = self.me.position
        if position is None:  # own position is always observable
            raise ValueError(f"agent {self.index} has no observable position")
        return position

    @property
    def teammate_indices(self) -> Tuple[int, ...]:
        return tuple(i for i in self.team if i != self.index)
