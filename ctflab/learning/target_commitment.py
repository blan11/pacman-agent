"""Legal option-boundary clocks shared by training and exported team inference (AI-1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from ctflab.learning import targets as T  # noqa: N812

_C = T.CONTEXT_INDEX
_MATE_DEFENSIVE = [T.TEAMMATE_INDEX[f"mate_kind_{k}"] for k in sorted(T.DEFENSIVE)]
_MATE_NONE = T.TEAMMATE_INDEX["mate_none"]
EVENTS = (
    "first",
    "no_current",
    "expired",
    "enemy_seen",  # an opponent became visible or invisible
    "invaders",  # number of opponents on our side changed
    "dropped",  # my carried food fell (banked or died)
    "crossed",  # I crossed the border (either way)
    "race",  # race emergency began
    "capsule_lost",  # an opponent ate one of our capsules
    "capsule_eaten",  # we ate one of theirs
    "scared",  # I became scared
    "mate",  # the teammate switched between defence and offence (allocation), or its target became unknown
    "enemy_window",  # v2 only: enemy scared window starts, resets or expires
)
BIT = {name: 1 << i for i, name in enumerate(EVENTS)}
STRUCTURAL = BIT["first"] | BIT["no_current"] | BIT["expired"]


@dataclass(frozen=True)
class Behaviour:
    hold: int = 1  # own moves a decision stays in force at most (1 = every move is a decision)
    events: bool = True  # urgent events end a hold early
    epsilon: float = 0.0  # uniform-candidate mixture of the behaviour policy

    def __post_init__(self) -> None:
        if self.hold < 1:
            raise ValueError("hold must be at least 1 own move")
        if not 0.0 <= self.epsilon < 1.0:
            raise ValueError("epsilon must be in [0, 1)")


def decision_events(
    prev: Optional[Tuple[Sequence[float], Sequence[float]]], context: Sequence[float], mate: Sequence[float]
) -> int:
    """Urgent-event bits between an agent's previous move and this one (from legal features only)."""
    if prev is None:
        return BIT["first"]
    before, mate_before = prev
    bits = 0

    def changed(name: str) -> bool:
        return before[_C[name]] != context[_C[name]]

    if changed("enemy0_seen") or changed("enemy1_seen"):
        bits |= BIT["enemy_seen"]
    if changed("invaders"):
        bits |= BIT["invaders"]
    if context[_C["my_carrying"]] < before[_C["my_carrying"]]:
        bits |= BIT["dropped"]
    if changed("at_home"):
        bits |= BIT["crossed"]
    if context[_C["race_emergency"]] > before[_C["race_emergency"]]:
        bits |= BIT["race"]
    if context[_C["capsules_to_defend"]] < before[_C["capsules_to_defend"]]:
        bits |= BIT["capsule_lost"]
    if context[_C["capsules_to_eat"]] < before[_C["capsules_to_eat"]]:
        bits |= BIT["capsule_eaten"]
    if context[_C["my_scared"]] > 0 >= before[_C["my_scared"]]:
        bits |= BIT["scared"]
    if len(context) > len(T.CONTEXT) and any(
        context[_C[name]] > before[_C[name]] or (context[_C[name]] == 0 < before[_C[name]])
        for name in ("enemy0_scared", "enemy1_scared")
    ):
        bits |= BIT["enemy_window"]
    if _allocation(mate) != _allocation(mate_before):
        bits |= BIT["mate"]
    return bits


def _allocation(mate: Sequence[float]) -> Tuple[bool, bool]:
    """(teammate's target unknown, teammate defending): only allocation changes interrupt a hold (a change
    of offensive target would let each teammate's decision trigger the other's)."""
    capsule_guard = len(mate) > len(T.TEAMMATE) and mate[len(T.TEAMMATE)] > 0.5
    return mate[_MATE_NONE] > 0.5, capsule_guard or any(mate[i] > 0.5 for i in _MATE_DEFENSIVE)


class DecisionState:
    __slots__ = ("held", "prev")

    def __init__(self) -> None:
        self.held = 0  # own moves held since the last decision
        self.prev: Optional[Tuple[Sequence[float], Sequence[float]]] = None
