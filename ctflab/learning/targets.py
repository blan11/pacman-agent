"""Target selection (TS1, ADR-0023 §13/§14): candidate kinds, feature schema, masking and the selection rule.

Standard library only (contest-bound). The candidate *generator* reads a `Situation` and therefore lives in
`ctflab.agents.skills.targeting` (layering: `learning` may not import `agents`); this module holds what the
generator, the plain-Python networks (`target_net`), the PyTorch twin and the demonstration format share.

A decision = one `CandidateSet`: a context vector, a teammate vector and a variable number of candidates,
each with a semantic key `(kind, cell, ref)` and a feature vector. Features are written raw by the generator
and normalised here (clip to `[-cap, cap]`, divide by `scale`; constants, not fitted), so data sets and
models agree on the meaning of every column. A schema is identified by its digest; exported weights carry it.

Order independence (§14.3): networks never see positions in the list; `canonical` sorts candidates by key
before inference so that summation order (and so every float) is the same however the generator ordered
them, and `select` breaks exact ties by the semantic key (lowest key wins), a fixed rule that does not
depend on the list order and that a policy cannot exploit (it is only reached on bit-identical scores).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from ctflab.core.types import Position

# --- candidate kinds ----------------------------------------------------------------------------

FOOD = "food"
CLUSTER = "cluster"
CAPSULE = "capsule"
ENTRY_WAIT = "entry_wait"  # go to a home-border cell and hold there (entry slack 1, T1's)
ENTRY_PRESS = "entry_press"  # go to it and step in and out under the survival floor (entry slack 0)
BANK = "bank"
HUNT = "hunt"
INTERCEPT = "intercept"
GUARD = "guard"
KINDS: Tuple[str, ...] = (FOOD, CLUSTER, CAPSULE, ENTRY_WAIT, ENTRY_PRESS, BANK, HUNT, INTERCEPT, GUARD)
OFFENSIVE = frozenset({FOOD, CLUSTER, CAPSULE, ENTRY_WAIT, ENTRY_PRESS, HUNT})
DEFENSIVE = frozenset({INTERCEPT, GUARD})
ENTRIES = frozenset({ENTRY_WAIT, ENTRY_PRESS})
KIND_ORDER = {kind: number for number, kind in enumerate(KINDS)}
NO_REF = -1

# Risk setting of the executor (§13: no learned risk mode in TS1; the argument stays for later research).
STRICT = "strict"
RISK_SETTINGS: Tuple[str, ...] = (STRICT,)

# Generation limits (§13). No other truncation exists: every candidate of every kind is kept.
NEAREST_FOOD = 30  # food = the nearest 30 pellets plus every pellet with a strict safe arrival
GUARD_STYLES = ("p12", "p11")  # guard refs: 0 = P12 pre-position, 1 = P11 choke post


class Key(NamedTuple):
    """The semantic identity of a candidate: what it targets, not where it sits in a list."""

    kind: str
    cell: Position
    ref: int = NO_REF  # invader index (intercept), guard style (guard), enemy index (hunt)

    def order(self) -> Tuple[int, Position, int]:
        return (KIND_ORDER[self.kind], self.cell, self.ref)


# --- features -----------------------------------------------------------------------------------


class Column(NamedTuple):
    name: str
    scale: float
    cap: float  # clip the raw value to [-cap, cap] before scaling


def _cols(spec: Sequence[Tuple[str, float, float]]) -> Tuple[Column, ...]:
    return tuple(Column(n, float(s), float(c)) for n, s, c in spec)


# Distances are raw maze moves (scaled by 40: a typical half-maze); counts are raw. Flags are 0 / 1.
D, DCAP = 40.0, 120.0
CONTEXT = _cols(
    (
        ("score", 10.0, 40.0),
        ("moves_left", 300.0, 300.0),
        ("food_to_eat", 20.0, 100.0),
        ("food_to_defend", 20.0, 100.0),
        ("to_win", 20.0, 100.0),  # pellets our team still has to bank to win
        ("to_lose", 20.0, 100.0),  # pellets the opponents still have to bank to win
        ("my_carrying", 5.0, 30.0),
        ("mate_carrying", 5.0, 30.0),
        ("my_scared", 40.0, 40.0),
        ("mate_scared", 40.0, 40.0),
        ("enemy0_scared", 40.0, 40.0),
        ("enemy1_scared", 40.0, 40.0),
        ("invaders", 2.0, 2.0),
        ("invaders_seen", 2.0, 2.0),
        ("invaders_carrying", 5.0, 40.0),
        ("enemy0_dist_me", D, DCAP),  # expected maze distance under the belief (exact when seen)
        ("enemy1_dist_me", D, DCAP),
        ("enemy0_dist_mate", D, DCAP),
        ("enemy1_dist_mate", D, DCAP),
        ("enemy_mass_home", 2.0, 2.0),  # summed belief mass of the opponents on our side
        ("enemy_spread", 50.0, 400.0),  # summed belief support sizes
        ("enemy0_seen", 1.0, 1.0),
        ("enemy1_seen", 1.0, 1.0),
        ("protect_lead", 1.0, 1.0),  # ahead and at most 40 own moves left
        ("defend_share", 1.0, 1.0),  # share of my moves so far with a defensive target
        ("since_crossing", 100.0, 300.0),  # own moves since I last stepped into enemy land
        ("since_offense", 100.0, 300.0),
        ("since_defense", 100.0, 300.0),
        ("my_blocked", 20.0, 100.0),  # consecutive moves at home with an offensive target, not crossing
        ("mate_blocked", 20.0, 100.0),
        ("both_blocked", 1.0, 1.0),
        ("at_home", 1.0, 1.0),
        ("home_distance", D, DCAP),
        ("my_deadline", 30.0, 30.0),  # strict escape deadline at my cell (capped)
        ("mate_at_home", 1.0, 1.0),
        ("mate_home_distance", D, DCAP),
        ("mate_engaged", 1.0, 1.0),  # the nearest opponent ghost is closer to my teammate than to me
        ("race_emergency", 1.0, 1.0),
        ("capsules_to_eat", 2.0, 4.0),
        ("capsules_to_defend", 2.0, 4.0),
        ("maze_size", 100.0, 1000.0),  # open cells / 10
    )
)
TEAMMATE = _cols(
    (
        *((f"mate_kind_{k}", 1.0, 1.0) for k in KINDS),
        ("mate_none", 1.0, 1.0),  # no decision of the teammate known yet (or it is not a target agent)
        ("mate_target_dist_me", D, DCAP),
        ("mate_target_dist_mate", D, DCAP),
        ("mate_target_depth", D, DCAP),
        ("mate_decision_age", 4.0, 20.0),  # own moves since the teammate's decision was written
        ("mate_present", 1.0, 1.0),  # the teammate's position is known (always on the own team)
    )
)
CANDIDATE = _cols(
    (
        *((f"kind_{k}", 1.0, 1.0) for k in KINDS),
        ("is_current", 1.0, 1.0),
        ("since_chosen", 20.0, 100.0),
        ("dist_me", D, DCAP),
        ("dist_mate", D, DCAP),
        ("to_border", D, DCAP),  # cell -> nearest home-border cell
        ("depth", D, DCAP),  # cell -> own side (0 on the own side)
        ("to_capsule", D, DCAP),  # cell -> nearest capsule to eat
        ("food_3", 10.0, 40.0),
        ("food_6", 10.0, 60.0),
        ("safe", 1.0, 1.0),  # strict safe arrival exists
        ("arrival", D, DCAP),  # strict safe arrival (capped when none)
        ("escape_slack", 10.0, 10.0),  # deadline - arrival (capped; -10 when unsafe)
        ("danger_2", 1.0, 2.0),  # belief probability of an unscared ghost within 2 moves
        ("danger_4", 1.0, 2.0),
        ("danger_time", 30.0, 30.0),  # earliest move an opponent could stand there (capped)
        ("cluster_size", 10.0, 30.0),
        ("cluster_span", D, DCAP),
        ("food_on_way", 10.0, 40.0),  # pellets on a near-shortest way to it (detour <= 2 moves)
        ("capsule_value", 40.0, 40.0),  # scared time left after the nearest ghost could reach it
        ("dist_enemy0", D, DCAP),
        ("dist_enemy1", D, DCAP),
        ("dist_nearest_enemy", D, DCAP),
        ("ghost_closer", 1.0, 1.0),  # a seen unscared ghost is closer to the cell than I am
        ("mate_target", 1.0, 1.0),  # it is the teammate's latest target
        ("dist_mate_target", D, DCAP),
        ("same_cluster_mate", 1.0, 1.0),
        ("crossing", 1.0, 1.0),  # reaching it needs a crossing from where I am
        ("contested", 1.0, 1.0),  # enemy-side target without a strict safe arrival
        ("no_progress", 20.0, 100.0),  # moves without getting closer while it was my target
        ("exposure", 30.0, 30.0),  # entries: moves before an opponent could stand next to it
        ("visible_defender", D, DCAP),  # entries: nearest seen unscared opponent ghost (capped when none)
        ("believed_defender", D, DCAP),  # entries: nearest expected opponent ghost position
        ("blocked_here", 20.0, 100.0),  # entries: moves I have waited at this entry
        ("mate_at_entry", 1.0, 1.0),  # entries: teammate within 1 move
        ("mate_heading", 1.0, 1.0),  # entries: teammate's target is this border cell
        ("defender_on_mate", 1.0, 1.0),  # entries: nearest opponent ghost is closer to my teammate
        ("invader_carrying", 5.0, 30.0),  # intercepts
        ("invader_seen", 1.0, 1.0),
        ("race_margin", 10.0, 40.0),  # intercepts: invader's moves to its exit - my moves to it
        ("scared_left", 40.0, 40.0),  # hunts: scared time left on arrival
        ("carrying", 5.0, 30.0),  # bank: my load
    )
)
SCHEMA_NAME = "targets-v1"


def digest() -> str:
    blob = json.dumps(
        {"name": SCHEMA_NAME, "kinds": KINDS, "c": CONTEXT, "t": TEAMMATE, "k": CANDIDATE}, sort_keys=True
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


CONTEXT_INDEX: Dict[str, int] = {c.name: i for i, c in enumerate(CONTEXT)}
TEAMMATE_INDEX: Dict[str, int] = {c.name: i for i, c in enumerate(TEAMMATE)}
CANDIDATE_INDEX: Dict[str, int] = {c.name: i for i, c in enumerate(CANDIDATE)}


def normalise(columns: Sequence[Column], raw: Sequence[float]) -> Tuple[float, ...]:
    if len(raw) != len(columns):
        raise ValueError(f"{len(raw)} raw values for {len(columns)} columns")
    return tuple(max(-c.cap, min(c.cap, float(v))) / c.scale for c, v in zip(columns, raw))


class Candidate(NamedTuple):
    key: Key
    features: Tuple[float, ...]  # normalised, len(CANDIDATE)


class CandidateSet(NamedTuple):
    """One decision's input. `mask[i]` False = the candidate stays visible (features, attention) but may
    not be chosen; `masked` names why (e.g. the teammate's identical food target)."""

    context: Tuple[float, ...]
    teammate: Tuple[float, ...]
    candidates: Tuple[Candidate, ...]
    mask: Tuple[bool, ...]
    masked: Tuple[Tuple[Key, str], ...] = ()

    def keys(self) -> List[Key]:
        return [c.key for c in self.candidates]


def canonical(cset: CandidateSet) -> CandidateSet:
    """The same set with candidates sorted by semantic key (and the mask with them)."""
    order = sorted(range(len(cset.candidates)), key=lambda i: cset.candidates[i].key.order())
    return cset._replace(
        candidates=tuple(cset.candidates[i] for i in order), mask=tuple(cset.mask[i] for i in order)
    )


def select(scores: Sequence[float], mask: Sequence[bool], keys: Sequence[Key]) -> Optional[int]:
    """Index of the best legal candidate; exact ties go to the lowest semantic key; NaN is never chosen."""
    if not (len(scores) == len(mask) == len(keys)):
        raise ValueError("scores, mask and keys differ in length")
    best: Optional[int] = None
    for i, (score, legal) in enumerate(zip(scores, mask)):
        if not legal or score != score:
            continue
        if (
            best is None
            or score > scores[best]
            or (score == scores[best] and keys[i].order() < keys[best].order())
        ):
            best = i
    return best


# AI-1: append-only schema. The v1 constants above remain immutable for frozen models.
CAPSULE_GUARD = "capsule_guard"
KIND_ORDER[CAPSULE_GUARD] = len(KINDS)
V2_KINDS = (*KINDS, CAPSULE_GUARD)
V2_CONTEXT = CONTEXT + _cols(
    (
        ("enemy_window", 1, 1),
        ("window_moves", 40, 40),
        ("window_food_returnable", 20, 100),
        ("incoming_mass", 2, 2),
        ("mate_engaged_invaders", 2, 2),
        *(
            (f"{side}_cap{j}_{who}_arrival", D, DCAP)
            for side in ("own", "enemy")
            for j in range(4)
            for who in ("me", "mate", "enemy")
        ),
        *(
            (f"invader{j}_{name}", D, DCAP)
            for j in range(2)
            for name in ("pellet1", "pellet2", "pellet3", "exit")
        ),
    )
)
V2_CONTEXT += _cols(
    tuple(
        (f"invader{j}_{target}_{axis}", 40, 120)
        for j in range(2)
        for target in ("pellet1", "pellet2", "pellet3", "exit")
        for axis in ("x", "y")
    )
    + tuple((f"invader{j}_present", 1, 1) for j in range(2))
)

V2_TEAMMATE = TEAMMATE + _cols(
    (
        ("mate_kind_capsule_guard", 1, 1),
        ("mate_target_x", 40, 120),
        ("mate_target_y", 40, 120),
        ("mate_remaining", 10, 100),
    )
)
V2_CANDIDATE = CANDIDATE + _cols(
    (
        ("kind_capsule_guard", 1, 1),
        ("mate_same_invader", 1, 1),
        ("mate_committed_distance", D, DCAP),
        ("capsule_race_margin", D, DCAP),
        ("window_returnable", 1, 1),
    )
)


# NG: retain all v2 columns and append only observation-derived inputs.
V3_CONTEXT_EXTRA = _cols(
    (
        ("scared_own", 40, 40),
        ("scared_mate", 40, 40),
        ("scared_enemy", 40, 40),
        ("invaders_observed", 2, 2),
        ("both_invading", 1, 1),
        ("capsule_race_margin_min", D, DCAP),
        ("our_window_remaining", 40, 40),
        ("their_window_remaining", 40, 40),
        ("lead_times_remaining", 20, 40),
    )
)
V3_MATE_EXTRA = _cols(tuple(("target_" + kind, 1, 1) for kind in V2_KINDS))
V3_RISK = ("safe", "normal", "bold")
V3_CANDIDATE_EXTRA = _cols(tuple(("risk_" + risk, 1, 1) for risk in V3_RISK))


def columns(version: int = 1) -> Tuple[Tuple[Column, ...], Tuple[Column, ...], Tuple[Column, ...]]:
    """Candidate, context and teammate columns for an explicitly selected schema."""
    if version == 1:
        return CANDIDATE, CONTEXT, TEAMMATE
    if version == 2:
        return V2_CANDIDATE, V2_CONTEXT, V2_TEAMMATE
    if version == 3:
        return V2_CANDIDATE + V3_CANDIDATE_EXTRA, V2_CONTEXT + V3_CONTEXT_EXTRA, V2_TEAMMATE + V3_MATE_EXTRA
    raise ValueError("unknown target schema version")


def schema_digest(version: int = 1) -> str:
    if version == 1:
        return digest()
    k, c, t = columns(version)
    schema = {"name": f"targets-v{version}", "kinds": V2_KINDS, "c": c, "t": t, "k": k}
    if version == 3:
        schema["risk"] = V3_RISK
    blob = json.dumps(schema, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def expand_weights(weights: Dict[str, Any]) -> Dict[str, Any]:
    """Zero columns appended to the three attention input encoders; no frozen weights are changed."""
    out = dict(weights)
    for prefix, old, new in zip(("cand", "ctx", "mate"), columns(1), columns(2)):
        rows = weights[prefix + ".0.w"]
        out[prefix + ".0.w"] = tuple(tuple(row) + (0.0,) * (len(new) - len(old)) for row in rows)
    return out


def expand_set(cset: CandidateSet) -> CandidateSet:
    """Parity/ablation input: no new options, all new columns exactly zero.

    Removing the new candidate is essential: selection masking alone does not remove
    its attention token. This function also accepts recorded v1 candidate sets.
    """
    k, c, t = columns(2)
    return cset._replace(
        context=cset.context + (0.0,) * (len(c) - len(cset.context)),
        teammate=cset.teammate + (0.0,) * (len(t) - len(cset.teammate)),
        candidates=tuple(
            Candidate(x.key, x.features + (0.0,) * (len(k) - len(x.features))) for x in cset.candidates
        ),
    )
