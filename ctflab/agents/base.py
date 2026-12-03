"""Contracts between policies, teams and the engine adapter.

- Policy:      one agent's decision logic (Observation -> Action).
- TeamContext: the per-team-instance blackboard shared by exactly two agents.
- TeamSpec:    a named team = two policy factories (coordinators arrive when a team needs one).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, Protocol, Tuple

from ctflab.core.observation import LayoutInfo, Observation
from ctflab.core.types import Action


class Policy(Protocol):
    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        """Called once from register_initial_state (15 s engine budget)."""

    def act(self, observation: Observation) -> Action:
        """Return a legal action; must respect the per-move time budget."""


PolicyFactory = Callable[[], Policy]


class TeamContext:
    """Mutable shared memory of ONE team instance in ONE game.

    Created per create_team() call, so two ctflab teams in the same process (self-play)
    never share state. Mutation is intentional here: it is the team's blackboard.
    """

    def __init__(self, is_red: bool, indices: Tuple[int, int], seed: int) -> None:
        self.is_red = is_red
        self.indices = indices
        self.seed = seed
        self.blackboard: Dict[str, Any] = {}

    def rng_for(self, index: int) -> random.Random:
        """Private RNG per agent: never touch the engine's global `random` stream."""
        return random.Random(self.seed * 1009 + index)


@dataclass(frozen=True)
class TeamSpec:
    name: str
    description: str
    policies: Tuple[PolicyFactory, PolicyFactory]
