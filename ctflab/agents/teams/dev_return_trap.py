"""dev-v1 #5 Return trap (evaluation only; TS3 R2-D1 PLAN §3): ambush on exit, offence opportunistic.

- Trapper (the higher-indexed agent): without a loaded invader it lurks deep inside our side (a cell at least
  `LURK_DEPTH` moves from our border, nearest on average to our food), letting empty invaders in. Once an
  invader carries food it heads for that invader's likely exit (our border cell nearest to it) and waits
  there, closing in only when the invader is within `CLOSE` moves.
- Raider (the lower-indexed agent): raids with the standard banking load; it joins the trap when two loaded
  invaders are on our side and it is home.

Identity invariant: the trapper never moves toward an invader that carries nothing (it only walks to its lurk
cell; the shared floor still eats an adjacent invader).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.postures import PostureAgent, border_cell_near, walk_home
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE

LURK_DEPTH = 6
CLOSE = 4


def loaded_invaders(sit: Situation) -> List[int]:
    return [e for e in sit.invaders() if sit.obs.agents[e].num_carrying > 0]


def lurk_cell(sit: Situation) -> Position:
    home = sit.data.home_graph(sit.is_red)
    border = [home.index[b] for b in sit.data.topology.home_border(sit.is_red) if b in home.index]
    depth = home.bfs_distances(border)
    food = [home.index[f] for f in sit.obs.food_to_defend if f in home.index]
    best: Optional[Tuple[float, Position]] = None
    deepest = max((d for d in depth if d < UNREACHABLE), default=0)
    floor = min(LURK_DEPTH, deepest)
    for i, cell in enumerate(home.cells):
        if depth[i] < floor or depth[i] >= UNREACHABLE:
            continue
        row = home.distances_from(cell)
        cost = sum(row[f] for f in food) / max(1, len(food))
        key = (cost, cell)
        if best is None or key < best:
            best = key
    return best[1] if best is not None else sit.me


class Trapper(PostureAgent):
    def __init__(self) -> None:
        super().__init__()
        self.food_count = -1
        self.lurk: Optional[Position] = None

    def decide(self, sit: Situation) -> Position:
        loaded = loaded_invaders(sit)
        if loaded:
            return self.trap(sit, loaded)
        if not sit.at_home:
            return self.defend(sit)  # retreats home first
        if self.lurk is None or len(sit.obs.food_to_defend) != self.food_count:
            self.food_count = len(sit.obs.food_to_defend)
            self.lurk = lurk_cell(sit)
        sit.memory.defending.pop(sit.obs.index, None)
        return walk_home(sit, self.lurk)

    def trap(self, sit: Situation, loaded: List[int]) -> Position:
        row = sit.graph.distances_from(sit.me)
        index = sit.graph.index
        taken = sit.memory.defending.get(sit.mate)
        options = [e for e in loaded if e != taken] or loaded
        invader = max(
            options, key=lambda e: (sit.obs.agents[e].num_carrying, -row[index[sit.estimate(e)]], -e)
        )
        target = sit.estimate(invader)
        if row[index[target]] <= CLOSE:
            return self.intercept(sit, invader)
        sit.memory.defending[sit.obs.index] = invader
        if not sit.at_home:
            return self.defend(sit)
        return walk_home(sit, border_cell_near(sit, target))


class TrapRaider(Trapper):
    def decide(self, sit: Situation) -> Position:
        loaded = loaded_invaders(sit)
        if len(loaded) >= 2 and sit.at_home:
            return self.trap(sit, loaded)
        return self.raid(sit)


SPECS = (
    TeamSpec(
        "dev_return_trap",
        "dev-v1 return trap: a hidden defender meets loaded invaders at their exit + a raider.",
        (TrapRaider, Trapper),
    ),
)
