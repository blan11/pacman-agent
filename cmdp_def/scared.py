"""Observation-only capsule-window movement for the CW tree."""
from ctflab.maps import UNREACHABLE
from ctflab.tactics.interception import escape_lead

from . import DefensiveTargetAgent
from .pursuit import H, L, W

ACTION_STEPS = (("North", (0, 1)), ("South", (0, -1)), ("East", (1, 0)),
                ("West", (-1, 0)), ("Stop", (0, 0)))
STATUS = {W: (0, "W"), H: (1, "H"), L: (2, "L")}


def choices(cell, options):
    for action, (dx, dy) in ACTION_STEPS:
        if action in options:
            yield action, (cell[0] + dx, cell[1] + dy)


def legal_from(graph, cell):
    return (*graph.neighbors_of(cell), cell)


def survival(sit, proposed, intended, threats):
    home = sit.data.home_graph(sit.is_red)
    timer = sit.obs.me.scared_timer
    if timer == 0 or proposed not in home.index:
        return proposed, "none"
    cutoff = min(timer, 2)
    graph = sit.graph

    def clearance(cell):
        return min((graph.distance(cell, enemy) for enemy in threats), default=UNREACHABLE)

    def safe(cell):
        return clearance(cell) >= (cutoff if cell in home.index else 2)

    def rank(item):
        action, cell = item
        # `choices` emits actions in the registered tie-break order.
        return graph.distance(cell, intended), -sum(safe(next_cell) for next_cell in legal_from(graph, cell))

    if safe(proposed):
        return proposed, "none"
    legal = list(choices(sit.me, sit.obs.legal_actions))
    pool = [item for item in legal if safe(item[1])]
    if pool:
        return min(pool, key=rank)[1], "survive_override"
    return min(legal, key=lambda item: (-clearance(item[1]), *rank(item)))[1], "no_safe_move"


def ambush(sit, tables):
    obs = sit.obs
    home = sit.data.home_graph(sit.is_red)
    if not sit.at_home or obs.me.is_pacman or not 2 <= obs.me.scared_timer <= 10:
        return None
    invaders = [obs.agents[i] for i in obs.opponents
                if obs.agents[i].is_pacman and obs.agents[i].position in home.index]

    def nearest(cell):
        reachable = [i for i in invaders if home.distance(cell, i.position) < UNREACHABLE]
        return min(reachable, key=lambda i: (home.distance(cell, i.position), -i.num_carrying, i.index),
                   default=None)

    target = nearest(sit.me)
    if target is None:
        return None
    mine = home.distance(sit.me, target.position), obs.index
    for seat in obs.teammate_indices:
        mate = obs.agents[seat]
        if (not mate.is_pacman and 2 <= mate.scared_timer <= 10 and mate.position in home.index
                and nearest(mate.position) == target
                and (home.distance(mate.position, target.position), seat) < mine):
            return None

    caps = frozenset(obs.capsules_to_defend)
    table = tables.get(caps)
    if table is None or target.position in caps:
        return None
    geometry = table.geometry
    n = len(geometry.cells)
    target_index = geometry.index[target.position]
    exits = (*geometry.border, *sorted(caps))
    posts = []
    for cell in home.cells:
        travel = home.distance(sit.me, cell)
        if travel >= obs.me.scared_timer or home.distance(cell, target.position) < 2:
            continue
        status, label = STATUS[table.defender[geometry.index[cell] * n + target_index]]
        posts.append(((status, escape_lead(home, cell, target.position, exits), travel, cell), label))
    if not posts:
        return None
    (_, _, travel, post), label = min(posts)
    step = next(cell for _, cell in choices(sit.me, obs.legal_actions)
                if cell in home.index and (cell == post if not travel else home.distance(cell, post) == travel - 1))
    return step, post, label, target.index


class ScaredTargetAgent(DefensiveTargetAgent):
    def __init__(self, *args, scared_policy, **kwargs):
        super().__init__(*args, **kwargs)
        self.scared_policy = scared_policy
        self.cw_decision = {}

    def _execute(self, sit, proposed):
        base = super()._execute(sit, proposed)
        ai_action = sit.action_to(base.cell)
        base_cell = next(cell for move, cell in choices(sit.me, sit.obs.legal_actions) if move == ai_action)
        threats = tuple(sorted(sit.obs.agents[i].position for i in sit.obs.opponents
                               if sit.obs.agents[i].position is not None))
        post = (ambush(sit, self.executor.helper.tables)
                if self.scared_policy == "survive_ambush" else None)
        candidate = post[0] if post else base_cell
        target = base.key.cell if base.key is not None else base_cell
        cell, override = survival(sit, candidate, target, threats)
        self.cw_decision = dict(
            cw_mode=self.scared_policy,
            cw_action="ambush_step" if post and override == "none" else override,
            cw_threats=threats, cw_post=post[1] if post else None,
            cw_post_status=post[2] if post else None, cw_target=post[3] if post else None,
            cw_ai1_action=ai_action,
        )
        return base if cell == base_cell else base._replace(cell=cell)
