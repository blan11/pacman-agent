"""Build engine agent pairs from team specs; backs every competition-compatible entrypoint.

The engine calls create_team(first_index, second_index, is_red, **options) where options come
from --redOpts/--blueOpts as strings (or the int 1 for bare keys). The official tournament
passes no options, so defaults must be competition-ready.
"""

from __future__ import annotations

from typing import Any, List

from ctflab.agents.base import TeamContext, TeamSpec
from ctflab.agents.catalogue import DEFAULT_TEAM, get_team
from ctflab.engine.adapter import PolicyAgent

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})
_IGNORED_OPTIONS = frozenset({"num_training"})  # added by the engine's -x flag


def _parse_bool(name: str, value: Any) -> bool:
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"option {name} must be one of {sorted(_TRUE | _FALSE)}, got {value!r}")


def _parse_int(name: str, value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"option {name} must be an integer, got {value!r}") from None


def build_team(
    spec: TeamSpec, first_index: int, second_index: int, is_red: bool, seed: int = 0, strict: bool = False
) -> List[PolicyAgent]:
    context = TeamContext(is_red=is_red, indices=(first_index, second_index), seed=seed)
    first_factory, second_factory = spec.policies
    return [
        PolicyAgent(first_index, first_factory(), context, strict),
        PolicyAgent(second_index, second_factory(), context, strict),
    ]


def create_team(
    first_index: int,
    second_index: int,
    is_red: bool,
    team: Any = DEFAULT_TEAM,
    seed: Any = 0,
    strict: Any = False,
    **options: Any,
) -> List[PolicyAgent]:
    unknown = sorted(set(options) - _IGNORED_OPTIONS)
    if unknown:
        raise ValueError(f"unknown team options: {', '.join(unknown)}")
    return build_team(
        get_team(str(team)),
        first_index,
        second_index,
        is_red,
        seed=_parse_int("seed", seed),
        strict=_parse_bool("strict", strict),
    )
