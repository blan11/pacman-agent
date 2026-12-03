"""Observation-only geometry for A3X."""
from __future__ import annotations

from collections import deque

D_CARRY_MIN = 5  # A single bank of this size justifies one defender leaving offense.
D_LATE_CARRY_MIN = 3  # Smaller banks matter when a lead has little time to recover.
D_FOOD_AGE = 8  # Bound the staleness of the last exactly located invasion.
D_SLACK = 2  # Allow two moves of slack in the race to the escape route.
D_COMMIT_MAX = 30  # Bound the fraction of a game spent on one recall.
D_COOLDOWN = 4  # Let a released seat make several moves before another recall.
CO_RADIUS = 8  # Limit the attack route exposed before the power-up.
CO_THREAT = 5  # Require nearby visible danger before intervening.
CO_ESCAPE_MARGIN = 6  # Reserve six own moves from the 40-move power window.
CO_ALREADY_SCARED = 10  # Avoid consuming a capsule while a useful window remains.
CO_FAILURES = 2  # Tolerate a single transient loss of a route certificate.
CH_FOOD_AGE = 4  # Capsule races need fresher positions than border recalls.
CH_RADIUS = 10  # Provide lead time to cover a route before the invader arrives.
CH_MARGIN = 1  # Arrive before the invader rather than tie.
CH_QUIET = 6  # Allow brief visibility gaps without dropping a guard.
CH_COMMIT_MAX = 40  # Cap a guard commitment at one scared window.
LATE_PLIES = 300  # Last quarter of a standard 1,200-ply game.
SCARED_TIME = 40  # Pinned engine resets both opposing timers on a capsule eat.
SIGHT = 5  # Pinned engine uses either teammate's Manhattan sight.
SONAR_ERROR = 6  # Pinned engine adds integer noise in [-6, 6].


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def sources(view, graph, home, me, mate):
    if view.position is not None:
        return (graph.index[view.position],)
    return tuple(
        graph.index[cell] for cell in graph.cells
        if (cell in home) == view.is_pacman
        and manhattan(me, cell) > SIGHT
        and manhattan(mate, cell) > SIGHT
        and (view.noisy_distance is None or
             abs(manhattan(me, cell) - view.noisy_distance) <= SONAR_ERROR)
    )


def travel_layers(graph, positions, count):
    """Exact reachable sets after each number of unit moves, including Stop."""
    layers = [frozenset(positions)]
    for _ in range(count):
        frontier = layers[-1]
        layers.append(frontier.union(neighbor for cell in frontier for neighbor in graph.neighbors[cell]))
    return layers


def safe_paths(graph, home, obs, start, goals, limit, capsules, actor=None):
    """Search fixed approaches against all observation-consistent opponent moves.

    On a normal enemy-side cell check collision both on entry and after the
    enemy moves. The timer is read before collision. Scared ghosts eaten on
    either ply respawn at their public start cell with timer zero. A capsule
    is terminal: its consumption protects the arrival before any collision.
    """
    limit = min(limit, CO_RADIUS)
    if not goals or limit <= 0:
        return {}
    actor = obs.index if actor is None else actor
    me = obs.agents[obs.index].position
    mate = next(obs.agents[i].position for i in obs.team if i != obs.index)
    n = len(obs.agents)
    actor_offset = (actor - obs.index) % n
    fields = []
    scared = []
    for i in obs.opponents:
        view = obs.agents[i]
        possible = sources(view, graph, home, me, mate)
        if not possible:
            return {}
        offset = int(0 < (i - obs.index) % n < actor_offset)
        spawn = graph.index[view.start_position]
        if view.scared_timer == 0:
            distances = (graph.distances_from(view.position) if view.position is not None
                         else graph.bfs_distances(possible))
            if offset and start not in home and distances[graph.index[start]] <= offset:
                return {}
            fields.append((distances, offset, spawn))
        else:
            if view.scared_timer > offset:
                frontier = travel_layers(graph, possible, offset)[-1]
                scared.append((view.scared_timer - offset, spawn, frontier, frozenset()))
            else:
                fields.append((graph.bfs_distances(possible), offset, spawn))

    start = graph.index[start]
    goal_rows = tuple(graph.distances_from(goal) for goal in goals)
    queue = deque([(start, (), tuple(scared))])
    best = {}
    seen = {(start, tuple(scared))}
    # Each queued state is reached by at most CO_RADIUS unit moves and each
    # position expansion visits a subset of the finite maze graph.
    while queue and len(best) < len(goals):
        node, path, states = queue.popleft()
        step = len(path) + 1
        options = graph.neighbors[node]
        if states:
            options = (*options, node)  # Stop can alter a scared ghost's collision history.
        for neighbor in options:
            if min(row[neighbor] for row in goal_rows) > limit - step:
                continue
            cell = graph.cells[neighbor]
            if cell in capsules:
                if cell in goals and not any(
                    (spawn == neighbor or spawn in graph.neighbors[neighbor]) and
                    (neighbor in resting or neighbor in respawned)
                    for _, spawn, resting, respawned in states
                ) and not any(
                    (spawn == neighbor or spawn in graph.neighbors[neighbor]) and
                    distance[neighbor] <= step + offset - 1
                    for distance, offset, spawn in fields
                ):
                    best.setdefault(cell, path + (cell,))
                continue
            if cell in home:
                if cell in goals:
                    best.setdefault(cell, path + (cell,))
                continue
            if any(distance[neighbor] <= step + offset for distance, offset, _ in fields):
                continue
            after = []
            for timer, spawn, resting, respawned in states:
                can_enter = travel_layers(graph, respawned, 1)[-1]
                if neighbor in can_enter:
                    break
                if timer == 0:
                    reach = travel_layers(graph, resting, 1)[-1]
                    if neighbor in reach:
                        break
                    after.append((0, spawn, reach, can_enter))
                    continue
                # A ghost already on the destination dies before its own turn.
                # One entering the destination dies during that turn instead.
                present = resting - {neighbor}
                reach = travel_layers(graph, present, 1)[-1]
                resurrected = set(can_enter)
                if neighbor in resting:
                    resurrected.update(travel_layers(graph, (spawn,), 1)[-1])
                if neighbor in reach:
                    resurrected.add(spawn)
                if neighbor in resurrected:
                    break
                after.append((timer - 1, spawn, reach - {neighbor}, frozenset(resurrected)))
            else:
                state = (neighbor, tuple(after))
                if cell in goals:
                    best.setdefault(cell, path + (cell,))
                if step < limit and state not in seen:
                    seen.add(state)
                    queue.append((neighbor, path + (cell,), state[1]))
    return best


def recalled_seat(graph, topology, obs, invader, age, eligible):
    border = topology.home_border(obs.is_red)
    row = graph.distances_from(invader)
    opponent_home_distance = topology.home_distance(not obs.is_red)
    distance_to_escape = opponent_home_distance[graph.index[invader]]
    escape = set(border)
    home = topology.red_cells if obs.is_red else topology.blue_cells
    escape.update(cell for cell in home
                  if row[graph.index[cell]] + opponent_home_distance[graph.index[cell]]
                  == distance_to_escape)
    home_distance = topology.home_distance(obs.is_red)
    feasible = [
        i for i in eligible
        if any(graph.distance(obs.agents[i].position, x)
               <= max(0, row[graph.index[x]] - age) + D_SLACK for x in escape)
    ]
    return min(feasible, default=None, key=lambda i: (
        home_distance[graph.index[obs.agents[i].position]],
        obs.agents[i].num_carrying, i,
    ))


class History:
    def __init__(self, observation):
        self.previous = observation
        self.food = {}
        self.recall = None
        self.cooldown = {}
        self.capsules = {}

    def update(self, obs):
        before = self.previous
        if before is obs:
            return
        self.previous = obs
        n = len(obs.agents)
        elapsed = before.plies_left - obs.plies_left
        if elapsed <= 0:
            return
        missing = before.food_to_defend - obs.food_to_defend
        for i in obs.opponents:
            view, old = obs.agents[i], before.agents[i]
            offset = (obs.index - i) % n
            moves = (elapsed - offset) // n + 1 if elapsed >= offset else 0
            if (not view.is_pacman or view.num_returned != old.num_returned
                    or view.num_carrying < old.num_carrying):
                self.food.pop(i, None)
            elif moves == 1 and len(missing) == 1 and view.num_carrying == old.num_carrying + 1:
                self.food[i] = (next(iter(missing)), obs.plies_left + offset)
            elif i in self.food and elapsed > n:
                self.food.pop(i, None)

    def locate(self, obs, enemy, max_age):
        seen = obs.agents[enemy].position
        if seen is not None:
            return seen, 0
        if enemy in self.food:
            cell, when = self.food[enemy]
            age = (when - obs.plies_left) // len(obs.agents)
            if age <= max_age:
                return cell, age
        return None
