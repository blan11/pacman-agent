"""A coordinator whose role assignment comes from an exported network (Phase 10, M2; decisions M3c).

`LearnedCoordinator` replaces only `propose`: the team view is turned into the schema's features, the
network scores the four assignments, the best legal one is proposed. Everything else is unchanged: the
`Coordinator` frame applies the proposal, and the agents execute their roles with the same classical
skills, navigation and safety rules as under a hand-written coordinator.

When the network is asked is the coordinator's `Decision` structure. The default asks at every move of
either teammate (M2, M3a, M3b). A committed structure keeps the chosen assignment for both teammates for
at least `commit` moves and at most `limit`; in between, the network is not evaluated and the roles in
force are simply kept. A commitment ends early only for an urgent event (the opponents' load would end
the game, or an invader newly in sight), and, with `events`, once `commit` moves have passed and the
situation has changed. An early end is a new decision of the network, never a hand-written role.
The same class makes the decisions in training and in a contest game.

The network sees `TeamView.features()` and nothing else: legal, team-shared information.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional, Tuple

from ctflab.agents.skills.coordination import DEFEND, RAID, Coordinator, Role, Roles, TeamView
from ctflab.learning.mlp import Strategist, load_strategist
from ctflab.learning.schema import ASSIGNMENTS, assignment_index


class Decision(NamedTuple):
    """When the strategist decides. Durations are counted in moves of the team (either teammate)."""

    commit: int = 1  # moves a decision is kept at least
    limit: int = 1  # moves after which a new decision is made at the latest
    events: bool = False  # between `commit` and `limit`: decide again when the situation has changed
    urgent: bool = True  # an urgent event ends a commitment at once

    def checked(self) -> Decision:
        if not 1 <= self.commit <= self.limit:
            raise ValueError(
                f"a decision structure needs 1 <= commit <= limit, got {self.commit}, {self.limit}"
            )
        return self

    @property
    def every_move(self) -> bool:
        return self.limit == 1


EVERY_MOVE = Decision()  # the structure of M2, M3a and M3b
Situation = Tuple[Any, ...]


def situation(view: TeamView) -> Situation:
    """What a change of counts as an event: the emergency flag, which opponents invade and which invaders
    are in sight, which teammates are at home, who is scared, and the score."""
    return (
        view.emergency,
        sum(1 for e in view.enemies if e.invading and e.seen),
        tuple(e.invading for e in view.enemies),
        tuple(m.at_home for m in view.mates),
        tuple(m.scared > 0 for m in view.mates),
        tuple(e.scared > 0 for e in view.enemies),
        view.score,
    )


def urgent_change(before: Situation, now: Situation) -> bool:
    """The emergency flag was raised, or more invaders are in sight than at the decision."""
    return bool((now[0] and not before[0]) or now[1] > before[1])


def view_assignment(view: TeamView) -> int:
    """The assignment in force in `view` (mates in agent order)."""
    kinds = dict(view.roles)
    first, second = (kinds.get(m.agent) == DEFEND for m in view.mates)
    return assignment_index(first, second)


def roles_assignment(view: TeamView, roles: Roles) -> int:
    first, second = (roles[m.agent].kind == DEFEND for m in view.mates)
    return assignment_index(first, second)


class LearnedCoordinator(Coordinator):
    """Role assignment by an exported strategist network. One network evaluation per decision."""

    hold = 0  # like the rule it imitates: the network sees the roles in force and keeps them itself
    model = ""  # name of the exported model (set by `learned`)
    # When the network is asked. None = the structure the model was trained in (stored in the exported
    # module), so that a model is never deployed in another structure by oversight; `learned` can set one.
    decision: Optional[Decision] = None

    def __init__(self, strategist: Optional[Strategist] = None) -> None:
        super().__init__()
        self.strategist = strategist if strategist is not None else load_strategist(self.model)
        self.structure = (self.decision or Decision(*self.strategist.decision)).checked()
        self.decided_at: Optional[int] = None  # the coordinator's turn of the decision in force
        self.decided_in: Situation = ()
        self.decisions = 0

    def initial(self, indices: Tuple[int, ...]) -> Roles:
        return {i: Role(RAID) for i in indices}

    def choose(self, view: TeamView) -> int:
        choice = self.strategist.choose(view.features())
        return view_assignment(view) if choice is None else choice  # no usable score: keep the roles

    def due(self, view: TeamView) -> bool:
        """Whether a new decision is made at this move (see `Decision`)."""
        if self.decided_at is None:
            return True
        age = self.turn - self.decided_at
        if age >= self.structure.limit:
            return True
        now = situation(view)
        if self.structure.urgent and urgent_change(self.decided_in, now):
            return True
        return self.structure.events and age >= self.structure.commit and now != self.decided_in

    def propose(self, view: TeamView) -> Roles:
        if not self.due(view):
            return self.roles  # the commitment holds for both teammates: nothing is evaluated or drawn
        self.decided_at, self.decided_in = self.turn, situation(view)
        self.decisions += 1
        roles: Roles = {}
        for mate, defends in zip(view.mates, ASSIGNMENTS[self.choose(view)]):
            if not defends:
                roles[mate.agent] = Role(RAID)
            elif self.roles[mate.agent].kind == DEFEND:
                roles[mate.agent] = self.roles[mate.agent]  # a defender keeps its guard style
            else:
                roles[mate.agent] = Role(DEFEND)
        return roles


def learned(model: str, decision: Optional[Decision] = None) -> Callable[[], Coordinator]:
    """A `LearnedCoordinator` class bound to the exported model `model` (a factory for `CoordinatedAgent`).
    Without `decision` the team decides in the structure the model was trained in; giving one overrides
    it (comparisons). The weights are loaded when a team is created, not when this module is imported."""
    if decision is None:
        return type("Learned_" + model, (LearnedCoordinator,), {"model": model})
    name = "Learned_" + model + ("" if decision.every_move else f"_c{decision.commit}_{decision.limit}")
    return type(name, (LearnedCoordinator,), {"model": model, "decision": decision.checked()})
