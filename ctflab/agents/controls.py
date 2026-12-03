"""Control policies used for wiring checks and sanity floors. Not members of the opponent pool."""

from __future__ import annotations

import random
from typing import Optional

from ctflab.agents.base import TeamContext
from ctflab.core.observation import LayoutInfo, Observation
from ctflab.core.types import STOP, Action


class StopPolicy:
    """Never moves."""

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        pass

    def act(self, observation: Observation) -> Action:
        return STOP


class RandomPolicy:
    """Uniformly random legal non-stop move, from a private seeded RNG."""

    def __init__(self) -> None:
        self._rng: Optional[random.Random] = None

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        self._rng = context.rng_for(observation.index)

    def act(self, observation: Observation) -> Action:
        if self._rng is None:
            raise RuntimeError("RandomPolicy.act called before setup")
        moves = [a for a in observation.legal_actions if a != STOP] or [STOP]
        return self._rng.choice(moves)
