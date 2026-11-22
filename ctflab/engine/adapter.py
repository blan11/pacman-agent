"""Wrap a ctflab Policy as an engine CaptureAgent and translate engine state into Observations.

This module is the observation boundary (docs/architecture/observation-contract.md). It may
read the engine-provided observation through public accessors plus two documented public-by-rule
fields: `data.timeleft` (plies left) and `data.layout` metadata (name, size).
"""

from __future__ import annotations

import logging
import time
from typing import Any, List, Optional, Sequence

from contest.capture_agents import CaptureAgent
from contest.util import TimeoutFunctionException

from ctflab.agents.base import Policy, TeamContext
from ctflab.core.observation import AgentView, LayoutInfo, Observation
from ctflab.core.types import STOP, Action

logger = logging.getLogger(__name__)


class IllegalActionError(RuntimeError):
    """A policy returned an action that is not legal in the current state (strict mode only)."""


def layout_info_from(game_state: Any) -> LayoutInfo:
    walls = game_state.get_walls()
    return LayoutInfo(
        name=str(game_state.data.layout.layout_name),
        width=walls.width,
        height=walls.height,
        walls=frozenset(walls.as_list(True)),
    )


def build_observation(game_state: Any, index: int) -> Observation:
    """Translate the engine observation handed to agent `index` into an Observation.

    At register_initial_state the engine passes the full start state; opponents then sit on
    their public start positions, so nothing hidden is exposed.
    """
    is_red = bool(game_state.is_on_red_team(index))
    distances = game_state.get_agent_distances() or None
    agents = []
    for i in range(game_state.get_num_agents()):
        state = game_state.get_agent_state(i)
        agents.append(
            AgentView(
                index=i,
                is_red=bool(game_state.is_on_red_team(i)),
                start_position=tuple(game_state.get_initial_agent_position(i)),
                position=game_state.get_agent_position(i),
                is_pacman=bool(state.is_pacman),
                scared_timer=int(state.scared_timer),
                num_carrying=int(state.num_carrying),
                num_returned=int(state.num_returned),
                noisy_distance=None if distances is None else int(distances[i]),
            )
        )
    red_food = frozenset(game_state.get_red_food().as_list())
    blue_food = frozenset(game_state.get_blue_food().as_list())
    red_capsules = frozenset(game_state.get_red_capsules())
    blue_capsules = frozenset(game_state.get_blue_capsules())
    team = tuple(game_state.get_red_team_indices() if is_red else game_state.get_blue_team_indices())
    opponents = tuple(game_state.get_blue_team_indices() if is_red else game_state.get_red_team_indices())
    return Observation(
        index=index,
        is_red=is_red,
        team=team,
        opponents=opponents,
        agents=tuple(agents),
        food_to_eat=blue_food if is_red else red_food,
        food_to_defend=red_food if is_red else blue_food,
        capsules_to_eat=blue_capsules if is_red else red_capsules,
        capsules_to_defend=red_capsules if is_red else blue_capsules,
        score=int(game_state.get_score()) * (1 if is_red else -1),
        plies_left=int(game_state.data.timeleft),
        legal_actions=tuple(game_state.get_legal_actions(index)),
    )


class PolicyAgent(CaptureAgent):  # type: ignore[misc]  # engine class is untyped
    """Engine-facing agent that delegates every decision to a ctflab Policy.

    strict=True  (tests, development): policy exceptions and illegal actions propagate.
    strict=False (competition default): they are logged to stderr and replaced by a safe
    fallback move, because an exception would forfeit the game. A failing setup disables the
    policy for the rest of the game (fallback moves only). The engine's own timeout exception
    is always re-raised: the time rules must not be evaded.
    """

    def __init__(self, index: int, policy: Policy, context: TeamContext, strict: bool) -> None:
        super().__init__(index)
        self.policy = policy
        self.context = context
        self.strict = strict
        self.layout: Optional[LayoutInfo] = None
        self.policy_disabled = False
        # Instrumentation (read by ctflab.evaluation; cheap enough to keep on in competition):
        self.setup_seconds = 0.0
        self.move_seconds: List[float] = []  # wall time of each choose_action call
        self.fallback_count = 0  # moves replaced by the safe fallback

    def register_initial_state(self, game_state: Any) -> None:
        # Deliberately skips CaptureAgent.register_initial_state: it precomputes the engine's
        # Dijkstra distancer, which ctflab replaces with its own map analysis.
        start = time.perf_counter()
        try:
            self._setup(game_state)
        finally:
            self.setup_seconds = time.perf_counter() - start

    def _setup(self, game_state: Any) -> None:
        self.red = game_state.is_on_red_team(self.index)
        self.register_team(self.get_team(game_state))
        try:
            self.layout = layout_info_from(game_state)
            self.policy.setup(self.layout, build_observation(game_state, self.index), self.context)
        except TimeoutFunctionException:
            raise  # the engine's 15 s startup limit
        except Exception:
            if self.strict:
                raise
            logger.exception("agent %d: policy setup raised; playing fallback moves only", self.index)
            self.policy_disabled = True

    def choose_action(self, game_state: Any) -> Action:
        start = time.perf_counter()
        try:
            return self._decide(game_state)
        finally:
            self.move_seconds.append(time.perf_counter() - start)

    def _decide(self, game_state: Any) -> Action:
        if self.policy_disabled:
            return self._fallback(game_state.get_legal_actions(self.index))
        try:
            observation = build_observation(game_state, self.index)
            action = self.policy.act(observation)
        except TimeoutFunctionException:
            raise  # the engine's 3 s SIGALRM limit: never mask a forfeit as a fallback move
        except Exception:
            if self.strict:
                raise
            logger.exception("agent %d: policy raised; playing fallback move", self.index)
            return self._fallback(game_state.get_legal_actions(self.index))
        if action not in observation.legal_actions:
            if self.strict:
                raise IllegalActionError(f"agent {self.index} chose illegal action {action!r}")
            logger.error("agent %d: illegal action %r; playing fallback move", self.index, action)
            return self._fallback(observation.legal_actions)
        return action

    def _fallback(self, legal_actions: Sequence[Action]) -> Action:
        self.fallback_count += 1
        return _fallback(legal_actions)

    def get_maze_distance(self, pos1: Any, pos2: Any) -> int:
        raise NotImplementedError("engine distancer not initialised for ctflab agents; use ctflab.maps")


def _fallback(legal_actions: Sequence[Action]) -> Action:
    """Safe move when the policy cannot be trusted: stand still if possible."""
    return STOP if STOP in legal_actions else legal_actions[0]
