# Educational extension of UC Berkeley's Capture the Flag framework.
# Original framework: http://ai.berkeley.edu (John DeNero and Dan Klein).
# Keep contest solutions private; see the framework's licensing notice.
"""Coordinated, observation-only capture team. Standard library dependencies only.

All submission code lives here because the official loader imports a file by path.
The benchmark-only tools are separate and never available to the playing agents.
"""
from collections import Counter, deque
from heapq import heappop, heappush
from math import exp
from time import perf_counter

from contest.capture_agents import CaptureAgent
from contest.game import Directions
from contest.util import nearest_point

INF = 100000
VECTORS = ((Directions.NORTH, (0, 1)), (Directions.SOUTH, (0, -1)),
           (Directions.EAST, (1, 0)), (Directions.WEST, (-1, 0)))


class EvaluationConfig:
    """Tunable policy parameters; options also support controlled ablations."""
    risk_weight = 3.0
    hidden_risk_weight = 0.65
    cluster_reward = 1.8
    return_cost = 0.30
    target_commitment = 2.5
    role_hold_moves = 24       # individual game moves, not team turns
    endgame_moves = 200
    stall_turns = 16
    recovery_turns = 10
    tactical_seconds = 0.035
    tactical_nodes = 1400
    tactical_depth = 2
    power_margin = 3
    capsule_max_travel = 24
    capsule_detour = 8
    capsule_search_seconds = 0.008
    capsule_search_nodes = 1600
    capsule_harvest_limit = 8
    capsule_food_radius = 12
    capsule_min_gain = 2.0
    capsule_cargo_value = 2.4
    capsule_food_value = 1.8
    capsule_team_value = 1.2
    capsule_route_risk = 0.7
    capsule_resource_cost = 4.0
    capsule_delay_detour = 2
    power_expiry_weight = 1.0

    def __init__(self, **options):
        for name in ('tracking', 'risk', 'tactics', 'dynamic', 'capsules', 'advanced_capsules', 'power_team', 'capsule_rush'):
            default = 'false' if name in ('power_team', 'capsule_rush') else 'true'
            setattr(self, name, str(options.get(name, default)).lower() not in ('0', 'false', 'no'))
        for name in ('risk_weight', 'hidden_risk_weight', 'cluster_reward', 'return_cost',
                     'target_commitment', 'tactical_seconds', 'capsule_min_gain', 'capsule_cargo_value',
                     'capsule_food_value', 'capsule_team_value', 'capsule_route_risk', 'capsule_resource_cost', 'power_expiry_weight'):
            if name in options:
                setattr(self, name, max(0.0, float(options[name])))


def create_team(first_index, second_index, is_red, first='StrategicAgent',
                second='StrategicAgent', num_training=0, **options):
    """Two real agent objects share only their own legally obtained observations."""
    classes = {'StrategicAgent': StrategicAgent}
    if first not in classes or second not in classes:
        raise ValueError('Supported agent class: StrategicAgent')
    team = TeamCoordinator((first_index, second_index), EvaluationConfig(**options))
    return [classes[first](first_index, team), classes[second](second_index, team)]


class MapAnalyzer:
    """Maze graph, lazy BFS cache, border distances and articulation trap gates."""
    def __init__(self, walls, red):
        self.width, self.height, self.red = walls.width, walls.height, red
        self.middle = walls.width // 2
        self.nodes = tuple(walls.as_list(False))
        self.graph = {}
        self.actions = {}
        cells = set(self.nodes)
        for p in self.nodes:
            x, y = p
            edges = [(a, (x + dx, y + dy)) for a, (dx, dy) in VECTORS
                     if (x + dx, y + dy) in cells]
            self.graph[p] = tuple(q for _, q in edges)
            self.actions[p] = dict(edges)
        bx = self.middle - 1 if red else self.middle
        ex = bx + (1 if red else -1)
        self.border = tuple((bx, y) for y in range(self.height)
                            if (bx, y) in cells and (ex, y) in cells)
        self.enemy_border = tuple((ex, p[1]) for p in self.border)
        self.home = frozenset(p for p in self.nodes if self.is_home(p))
        self.rows = {}
        self.home_distance = self.multi_distance(self.border)
        self.articulations = self._articulations()
        self.leaf_gate, self.leaf_depth = {}, {}
        # Territory-independent cul-de-sacs also matter when cornering invaders
        # on our own side. Trace degree-two corridors from each terminal cell.
        for leaf in self.nodes:
            if len(self.graph[leaf]) != 1:
                continue
            chain, previous, current = [leaf], leaf, self.graph[leaf][0]
            while len(self.graph[current]) == 2 and current not in chain:
                chain.append(current)
                nxt = next(q for q in self.graph[current] if q != previous)
                previous, current = current, nxt
            if len(self.graph[current]) >= 3:
                for depth, cell in enumerate(reversed(chain), 1):
                    self.leaf_gate[cell], self.leaf_depth[cell] = current, depth
        self.trap_gate, self.trap_size = {}, {}
        # Remove a gate and flood from home. Anything disconnected has only
        # that exit. Nested gates retain the smallest trapped region.
        for gate in sorted(self.articulations):
            reached = set(self.home) - {gate}
            queue = deque(reached)
            while queue:
                p = queue.popleft()
                for q in self.graph[p]:
                    if q != gate and q not in reached:
                        reached.add(q)
                        queue.append(q)
            unseen = cells - reached - {gate}
            while unseen:
                root = min(unseen)
                region = {root}
                queue = deque([root])
                unseen.remove(root)
                while queue:
                    p = queue.popleft()
                    for q in self.graph[p]:
                        if q in unseen:
                            unseen.remove(q)
                            region.add(q)
                            queue.append(q)
                # Disconnected components are unreachable, not tactical traps.
                if not any(gate in self.graph[p] for p in region):
                    continue
                for p in region:
                    if len(region) < self.trap_size.get(p, INF):
                        self.trap_size[p], self.trap_gate[p] = len(region), gate
        self.trap_depth = {p: self.distance(p, gate) for p, gate in self.trap_gate.items()}

        # Small/ordinary contest maps will need these rows for risk planning
        # anyway. Warm them during startup instead of charging the first action.
        # Very large unfamiliar maps retain lazy BFS with a bounded warmup.
        warmup_deadline = perf_counter() + 2.0
        for p in self.nodes:
            if perf_counter() >= warmup_deadline:
                break
            self.distances(p)

    def is_home(self, p):
        return (p[0] < self.middle) == self.red

    def _articulations(self):
        # Iterative Tarjan avoids recursion limits on long unfamiliar corridors.
        discovery, low, parent, children, result = {}, {}, {}, Counter(), set()
        clock = 0
        for root in self.nodes:
            if root in discovery:
                continue
            discovery[root] = low[root] = clock
            clock += 1
            parent[root] = None
            stack = [(root, iter(self.graph[root]))]
            while stack:
                p, edges = stack[-1]
                q = next(edges, None)
                if q is None:
                    stack.pop()
                    par = parent[p]
                    if par is None:
                        if children[p] > 1:
                            result.add(p)
                    else:
                        low[par] = min(low[par], low[p])
                        if parent[par] is not None and low[p] >= discovery[par]:
                            result.add(par)
                    continue
                if q not in discovery:
                    parent[q] = p
                    children[p] += 1
                    discovery[q] = low[q] = clock
                    clock += 1
                    stack.append((q, iter(self.graph[q])))
                elif q != parent[p]:
                    low[p] = min(low[p], discovery[q])
        return frozenset(result)

    def multi_distance(self, sources, allowed=None):
        distances = {p: 0 for p in sources if p in self.graph}
        queue = deque(distances)
        while queue:
            p = queue.popleft()
            for q in self.graph[p]:
                if q not in distances and (allowed is None or q in allowed):
                    distances[q] = distances[p] + 1
                    queue.append(q)
        return distances

    def distances(self, p):
        p = nearest_point(p) if p is not None else None
        if p not in self.graph:
            return {}
        if p not in self.rows:
            self.rows[p] = self.multi_distance((p,))
        return self.rows[p]

    def distance(self, p, q):
        if p is None or q is None:
            return INF
        return self.distances(p).get(nearest_point(q), INF)

    def step_toward(self, p, goal):
        if p == goal:
            return Directions.STOP
        return min(self.actions.get(p, {Directions.STOP: p}),
                   key=lambda a: self.distance(self.actions[p][a], goal))


class OpponentTracker:
    """Sparse probabilistic grid filter with exact turn counts and legal sensors."""
    def __init__(self, graph, opponents, state):
        self.map, self.opponents = graph, tuple(opponents)
        self.beliefs = {i: {state.get_initial_agent_position(i): 1.0} for i in opponents}
        self.last_seen = {}
        self.last_direction = {}
        self.clock = state.data.timeleft
        self.previous_observer = None

    def update(self, state, observer, team, missing):
        now = state.data.timeleft
        elapsed = 0 if self.clock is None else max(0, self.clock - now)
        origin = self.previous_observer
        if origin is None:
            # On the first team observation, the current observer and elapsed
            # moves determine which indices acted since public initialization.
            origin = (observer - elapsed) % state.get_num_agents()
        team_positions = [state.get_agent_position(i) for i in team]
        sonar = state.get_agent_distances()
        my_pos = state.get_agent_position(observer)
        moved = Counter((origin + t) % state.get_num_agents() for t in range(elapsed)) if origin is not None else Counter()
        for i in self.opponents:
            enemy = state.get_agent_state(i)
            visible = enemy.get_position()
            if visible is not None:
                p = nearest_point(visible)
                self.beliefs[i] = {p: 1.0}
                self.last_seen[i] = (p, now)
                self.last_direction[i] = enemy.get_direction()
                continue
            distribution = self.beliefs[i]
            for _ in range(min(moved[i], 8)):
                predicted = Counter()
                for p, prob in distribution.items():
                    edges = self.map.graph.get(p, ()) + (p,)
                    for q in edges:
                        predicted[q] += prob / len(edges)
                distribution = predicted
            # A respawn is possible after an unseen collision. Small spawn mass
            # prevents a filter lockout; observed captures become exact sightings.
            distribution = dict(distribution)
            spawn = state.get_initial_agent_position(i)
            distribution[spawn] = distribution.get(spawn, 0) + 0.015

            def allowed(p):
                if self.map.is_home(p) != enemy.is_pacman:
                    return False
                if enemy.is_pacman and state.has_food(*p):
                    return False
                # Engine visibility uses integer-truncated coordinates. Playing
                # agents normally occupy integers; half positions are handled
                # conservatively by the framework's forced movement interface.
                if any(q is not None and abs(p[0] - q[0]) + abs(p[1] - q[1]) <= 5
                       for q in team_positions):
                    return False
                return not sonar or state.get_distance_prob(
                    abs(p[0] - my_pos[0]) + abs(p[1] - my_pos[1]), sonar[i]) > 0

            filtered = {p: v for p, v in distribution.items() if allowed(p)}
            if not filtered:
                filtered = {p: 1.0 for p in self.map.nodes if allowed(p)}
            if missing and enemy.is_pacman:
                # Missing pellets are evidence, not certainty about which invader.
                for p in filtered:
                    d = min(self.map.distance(p, f) for f in missing)
                    filtered[p] *= 1.0 + 5.0 * exp(-d / 2.0)
            total = sum(filtered.values())
            self.beliefs[i] = {p: v / total for p, v in filtered.items()} if total else {}
        self.clock, self.previous_observer = now, observer


class TeamCoordinator:
    def __init__(self, indices, config):
        self.indices, self.config = tuple(indices), config
        self.map = None
        self.tracker = None
        self.intentions = {}
        self.defender = indices[1]
        self.role_clock = None
        self.defended_food = None
        self.incidents = []
        self.last_clock = None
        self.opponent_rush = False
        self.capsule_seen = False
        self.initial_capsules = None

    def initialize(self, state, red, opponents):
        # The official runner can reuse agent objects for several games.
        if self.map is None or self.last_clock is not None:
            self.map = MapAnalyzer(state.get_walls(), red)
            self.tracker = OpponentTracker(self.map, opponents, state)
            self.intentions = {}
            self.defender = self.indices[1]
            self.role_clock = None
            self.defended_food = None
            self.incidents = []
            self.last_clock = None
            self.opponent_rush = False
            self.capsule_seen = False
            self.initial_capsules = len(state.get_capsules())

    def update(self, agent, state):
        now = state.data.timeleft
        defended = set(agent.get_food_you_are_defending(state).as_list())
        missing = (self.defended_food - defended) if self.defended_food is not None else set()
        self.defended_food = defended
        self.incidents.extend((p, now) for p in sorted(missing))
        self.incidents = [(p, t) for p, t in self.incidents if t - now <= 48]
        if self.config.tracking:
            self.tracker.update(state, agent.index, self.indices, missing)
        invaders = [i for i in agent.get_opponents(state) if state.get_agent_state(i).is_pacman]
        score = agent.get_score(state)
        self.capsule_seen = self.capsule_seen or (self.initial_capsules is not None and len(state.get_capsules()) < self.initial_capsules)
        self.capsule_seen = self.capsule_seen or any(state.get_agent_state(i).scared_timer > 0 for i in range(state.get_num_agents()))
        if len(invaders) >= 2 and not self.capsule_seen:
            self.opponent_rush = True  # Public roles, before capsules alter behavior.
        emergency = len(invaders) > 1 and (score > 0 or len(defended) < 10)
        if self.config.dynamic and (invaders or self.incidents):
            goals = [state.get_agent_position(i) for i in invaders if state.get_agent_position(i) is not None]
            goals += [p for p, _ in self.incidents[-2:]]
            if not goals:
                goals = list(self.map.border)
            def cost(i):
                me = state.get_agent_state(i)
                pos = me.get_position()
                d = min((self.map.distance(pos, p) for p in goals), default=INF)
                return d + 3 * me.num_carrying + (8 if me.is_pacman else 0) + (10 if me.scared_timer > 5 else 0)
            proposed = min(self.indices, key=lambda i: (cost(i), i))
            elapsed = INF if self.role_clock is None else self.role_clock - now
            if proposed != self.defender and (elapsed >= self.config.role_hold_moves or cost(proposed) + 8 < cost(self.defender)):
                self.defender, self.role_clock = proposed, now
        self.last_clock = now
        if not self.config.dynamic:
            return 'DEFEND' if agent.index == self.indices[1] else 'ATTACK'
        turns = now / state.get_num_agents()
        # Enough time to preserve a deposited lead, but don't give up the middle
        # of a match simply because the first small deposit succeeded.
        safe_end = score > 0 and now < self.config.endgame_moves
        desperate = score < 0 and turns < 65
        me = state.get_agent_state(agent.index)
        near_invader = min((self.map.distance(me.get_position(), state.get_agent_position(i))
                            for i in invaders if state.get_agent_position(i) is not None), default=INF)
        if emergency or safe_end:
            if not safe_end and me.scared_timer > 8 and near_invader > 3:
                return 'ATTACK'
            return 'DEFEND'
        if agent.index == self.defender:
            if self.config.power_team and self.config.capsule_rush and self.opponent_rush and not invaders and not self.incidents:
                food = agent.get_food(state).as_list()
                nearest_food = min(food, key=lambda f: self.map.distance(me.get_position(), f), default=None)
                required = (self.map.distance(me.get_position(), nearest_food)
                            + self.map.home_distance.get(nearest_food, INF) + self.config.power_margin) if nearest_food else INF
                window = min((state.get_agent_state(i).scared_timer for i in agent.get_opponents(state)), default=0)
                mate = next(i for i in self.indices if i != agent.index)
                plan = self.intentions.get(mate)
                preparing = (plan and plan.get('capsule') is not None and now >= plan['clock'] - 12
                             and plan.get('travel', INF) <= 3 and required <= 14)
                if score <= 2 and required <= 10 and (window > required or preparing):
                    return 'RAID'
            me = state.get_agent_state(agent.index)
            near_invader = min((self.map.distance(me.get_position(), state.get_agent_position(i))
                                for i in invaders if state.get_agent_position(i) is not None), default=INF)
            if me.scared_timer > 8 and near_invader > 3:
                return 'ATTACK'
            if desperate and not (invaders and score + sum(state.get_agent_state(i).num_carrying for i in self.indices) > 0):
                return 'ATTACK'
            if invaders or self.incidents or score > 2 or state.get_agent_state(agent.index).scared_timer > 0:
                return 'DEFEND'
            # Maintain a ready reserve instead of sending both agents on long
            # opening routes. Opportunistic raids must be short and near an
            # already-reached crossing, with no likely incoming defender.
            food = agent.get_food(state).as_list()
            close_food = min((self.map.distance(me.get_position(), f) for f in food), default=INF)
            incoming_mass = 0.0
            if self.config.tracking:
                for belief in self.tracker.beliefs.values():
                    incoming_mass += sum(prob for p, prob in belief.items()
                                         if self.map.home_distance.get(p, INF) <= 4)
            if close_food <= 5 and incoming_mass < 0.15:
                return 'RAID'
            return 'DEFEND'
        return 'ATTACK'


class ThreatEstimator:
    def __init__(self, agent, state, pos):
        self.agent, self.state, self.pos = agent, state, pos
        self.map, self.config = agent.map, agent.team.config
        self.visible, self.hidden = [], []
        self.own_scared = state.get_agent_state(agent.index).scared_timer
        for i in agent.get_opponents(state):
            enemy = state.get_agent_state(i)
            p = enemy.get_position()
            if p is not None:
                self.visible.append((i, nearest_point(p), enemy.scared_timer))
            elif self.config.tracking:
                belief = agent.team.tracker.beliefs.get(i, {})
                # Use all mass, not a last-seen position asserted as true.
                self.hidden.append((i, belief, enemy.scared_timer))
        self.cache = {}

    def dangerous(self, p, q, timer, eta=0):
        if self.map.is_home(p):
            return self.own_scared > max(0, eta - 1) and self.map.is_home(q)
        return not self.map.is_home(q) and timer <= eta + 2

    def transition_danger(self, p, q, timer, horizon=2):
        """An enemy can cross the border and change collision roles this round."""
        if self.map.distance(p, q) > horizon + 1:
            return False
        if self.map.is_home(p):
            # A ghost across the border can invade and eat our scared defender.
            return (self.own_scared > 0 and not self.map.is_home(q)
                    and self.map.home_distance.get(q, INF) <= horizon)
        # A currently invading Pac-Man can deposit, become an active ghost,
        # and catch our attacker before its next decision.
        return (self.map.is_home(q) and timer <= horizon + 1
                and min((self.map.distance(q, b) for b in self.map.enemy_border), default=INF) <= horizon)

    def nearest(self, p, eta=0):
        return min((self.map.distance(p, q) for _, q, timer in self.visible
                    if self.dangerous(p, q, timer, eta)), default=INF)

    def risk(self, p, eta=0):
        if not self.config.risk:
            return 0.0
        key = (p, int(eta))
        if key in self.cache:
            return self.cache[key]
        value = 0.0
        for _, q, timer in self.visible:
            if self.dangerous(p, q, timer, eta):
                d = self.map.distance(p, q)
                value += 22.0 / (d + 1) ** 2
                if d <= 1:
                    value += 15
        for _, belief, timer in self.hidden:
            if self.map.is_home(p) and self.own_scared <= max(0, eta - 1):
                continue
            if not self.map.is_home(p) and timer > eta + 2:
                continue
            value += self.config.hidden_risk_weight * sum(
                prob * 15.0 / (self.map.distance(p, q) + 1) ** 2
                for q, prob in belief.items() if self.dangerous(p, q, timer, eta))
        self.cache[key] = value
        return value

    def trap_risk(self, target, travel):
        gate = self.map.trap_gate.get(target)
        if gate is None or not self.config.risk:
            return 0.0
        exit_time = travel + self.map.distance(target, gate)
        danger = min((self.map.distance(q, gate) for _, q, timer in self.visible
                      if not self.map.is_home(q) and timer <= exit_time + 2), default=INF)
        if danger <= exit_time + 1:
            # Caps inside a pocket can rescue us; target selection handles them.
            return 9 + min(20, self.map.trap_depth.get(target, 0) * 1.6)
        return 0.06 * self.map.trap_depth.get(target, 0)


class PathPlanner:
    """One risk-weighted Dijkstra per decision supplies paths to every candidate."""
    def __init__(self, graph):
        self.map = graph

    def routes(self, origin, threat, carry, defend=False):
        costs, length, first = {origin: 0.0}, {origin: 0}, {origin: Directions.STOP}
        queue = [(0.0, origin)]
        caution = threat.config.risk_weight * (1 + min(carry, 12) / 10.0)
        while queue:
            cost, p = heappop(queue)
            if cost != costs[p]:
                continue
            for action, q in self.map.actions[p].items():
                if defend and not self.map.is_home(q) and self.map.is_home(origin):
                    continue
                eta = length[p] + 1
                penalty = caution * threat.risk(q, eta)
                new = cost + 1 + penalty
                if new < costs.get(q, INF):
                    costs[q], length[q] = new, eta
                    first[q] = action if p == origin else first[p]
                    heappush(queue, (new, q))
        return costs, length, first


class AgentMemory:
    def __init__(self):
        self.target = None
        self.mode = 'ATTACK'
        self.history = deque(maxlen=10)
        self.last_position = None
        self.last_carry = 0
        self.last_returned = 0
        self.turns = 0
        self.recoveries = 0
        self.progress_turn = 0
        self.stalled = False
        self.recovery_target = None
        self.recovery_until = 0


class PowerClock:
    """Exact collision-time counts in the verified cyclic individual turn order."""
    @staticmethod
    def moves_before(observer, opponent, own_step, num_agents=4):
        event = num_agents * (max(1, own_step) - 1)
        offset = (opponent - observer) % num_agents
        return max(0, (event - offset + num_agents - 1) // num_agents)

    @classmethod
    def remaining(cls, timer, observer, opponent, own_step, num_agents=4):
        return max(0, timer - cls.moves_before(observer, opponent, own_step, num_agents))


class CapsuleStrategy:
    """Small strategic resource planner; all inputs are team observations.

    Capsule approach uses bounded A* on (position, arrival-turn), while the
    existing ordinary Dijkstra and defensive policy remain in charge elsewhere.
    Capsule consumption precedes collision, so target occupancy is not by itself
    a capture. Prefix interceptions and unscared respawns still matter.
    """
    def __init__(self, agent):
        self.agent, self.map, self.config = agent, agent.map, agent.team.config
        self.route_override = None
        self.decision = None

    def team_winning_action(self, state, pos, legal):
        """Prove a capsule -> enemy reply -> teammate winning deposit sequence.

        Only the next visible enemy is simulated. The other enemy has no turn
        before the teammate, and any stationary enemy touching either one-step
        endpoint is already visible. Banked points survive collision (KILL_POINTS
        is zero), so the teammate's final deposit can be checked analytically.
        """
        if not self.config.capsules or not self.config.advanced_capsules or state.get_num_agents() != 4:
            return None
        mate = next(i for i in self.agent.team.indices if i != self.agent.index)
        offset = (mate - self.agent.index) % 4
        if offset != 2 or state.data.timeleft <= offset:
            return None
        friend = state.get_agent_state(mate)
        friend_pos = friend.get_position()
        returned = sum(state.get_agent_state(i).num_returned for i in self.agent.team.indices)
        if not friend.is_pacman or friend.num_carrying <= 0 or returned + friend.num_carrying < self.agent.food_to_win:
            return None
        if friend_pos is None or friend_pos != nearest_point(friend_pos):
            return None
        if not any(self.map.is_home(self.map.actions.get(friend_pos, {}).get(a, friend_pos))
                   for a in state.get_legal_actions(mate)):
            return None
        enemy_index = (self.agent.index + 1) % 4
        if enemy_index not in self.agent.get_opponents(state):
            return None
        enemy = state.get_agent_state(enemy_index)
        enemy_pos = enemy.get_position()
        if enemy.is_pacman or enemy.num_carrying or enemy.scared_timer or enemy_pos is None:
            return None
        if self.map.distance(enemy_pos, friend_pos) > 1:
            return None
        caps = frozenset(self.agent.get_capsules(state))
        deadline = perf_counter() + self.config.tactical_seconds
        for action in legal:
            cap = self.map.actions.get(pos, {}).get(action, pos)
            if cap not in caps:
                continue
            pickup = state.generate_successor(self.agent.index, action)
            proved = True
            for response in pickup.get_legal_actions(enemy_index):
                if perf_counter() > deadline:
                    return None  # Never act on an incomplete universal check.
                after = pickup.generate_successor(enemy_index, response)
                if after.is_over():
                    proved = False
                    break
                future_friend = after.get_agent_state(mate)
                future_pos = future_friend.get_position()
                future_returned = sum(after.get_agent_state(i).num_returned for i in self.agent.team.indices)
                if (not future_friend.is_pacman or future_friend.num_carrying <= 0 or future_pos is None
                    or future_pos != nearest_point(future_pos)
                    or future_returned + future_friend.num_carrying < self.agent.food_to_win
                    or self.agent.get_score(after) + future_friend.num_carrying <= 0):
                    proved = False
                    break
                if not any(self.map.is_home(self.map.actions.get(future_pos, {}).get(a, future_pos))
                           for a in after.get_legal_actions(mate)):
                    proved = False
                    break
            if proved:
                self.decision = dict(capsule=cap, travel=1, team_win=True, mate=mate,
                                     arrival_clock=state.data.timeleft - 1)
                return action
        return None

    def active(self, threat, routes=None):
        if not self.config.advanced_capsules:
            return False
        if self.config.capsule_rush and self.agent.team.opponent_rush:
            return True
        me = threat.state.get_agent_state(self.agent.index)
        if not me.is_pacman or threat.nearest(threat.pos) > 3:
            return False
        caps = self.agent.get_capsules(threat.state)
        if any(self.map.distance(threat.pos, cap) <= 1 for cap in caps):
            return True
        if me.num_carrying >= 5 and routes is not None:
            home = min(self.map.border, key=lambda p: routes[0].get(p, INF), default=None)
            if home is not None and routes[1].get(home, 0) >= 5:
                return any(self.map.distance(threat.pos, cap) <= 8 for cap in caps)
        return False

    def approach(self, state, pos, cap, threat, carry):
        direct = self.map.distance(pos, cap)
        maximum = min(self.config.capsule_max_travel, direct + self.config.capsule_detour,
                      (state.data.timeleft - 1) // state.get_num_agents() + 1)
        if direct > maximum or direct >= INF:
            return None
        root = (pos, 0)
        queue = [(direct, 0.0, root)]
        costs, parents = {root: 0.0}, {}
        deadline = perf_counter() + self.config.capsule_search_seconds
        expanded = 0
        while queue and expanded < self.config.capsule_search_nodes:
            _, cost, key = heappop(queue)
            if cost != costs[key]:
                continue
            p, steps = key
            if p == cap:
                path, cursor = [], key
                while cursor != root:
                    previous, action = parents[cursor]
                    path.append((action, cursor[0]))
                    cursor = previous
                path.reverse()
                return dict(cost=cost, steps=steps, path=path)
            if steps >= maximum:
                continue
            expanded += 1
            if perf_counter() > deadline:
                break
            for action, q in self.map.actions[p].items():
                eta = steps + 1
                if q == cap:
                    risk = 0.0   # Consume -> scare -> collision, in that order.
                else:
                    risk = threat.risk(q, eta)
                    # A defender reaching a narrow prefix ahead of us may cut
                    # us off. This is a soft cost, not an absolute prohibition.
                    for _, enemy_pos, timer in threat.visible:
                        if not self.map.is_home(enemy_pos) and timer <= eta + 1:
                            if self.map.distance(enemy_pos, q) < eta and len(self.map.graph[q]) <= 2:
                                risk += 1.5
                new = cost + 1 + self.config.risk_weight * (1 + min(carry, 12) / 10) * risk
                nxt = (q, eta)
                if new < costs.get(nxt, INF):
                    costs[nxt] = new
                    parents[nxt] = (key, action)
                    heappush(queue, (new + self.map.distance(q, cap), new, nxt))
        return None

    def harvest_budget(self, state, origin, food, budget):
        """Bounded greedy yield estimate with a reserved return leg, not a tour solver."""
        remaining, here, elapsed, count = set(food), origin, 0, 0
        for _ in range(self.config.capsule_harvest_limit):
            candidates = [f for f in remaining if self.map.distance(origin, f) <= self.config.capsule_food_radius]
            if not candidates:
                break
            target = min(candidates, key=lambda f: (self.map.distance(here, f), self.map.home_distance.get(f, INF), f))
            elapsed += self.map.distance(here, target)
            if elapsed + self.map.home_distance.get(target, INF) + self.config.power_margin > budget:
                break
            count += 1
            remaining.remove(target)
            here = target
        return count

    def expiry_penalty(self, state, target, travel, threat):
        if not self.config.advanced_capsules or self.map.is_home(target):
            return 0.0
        exit_point = self.map.trap_gate.get(target)
        if exit_point is None:
            exit_point = min(self.map.enemy_border, key=lambda p: self.map.distance(target, p), default=target)
        exit_eta = travel + self.map.distance(target, exit_point) + 2
        penalty = 0.0
        entries = [(i, {p: 1.0}, timer) for i, p, timer in threat.visible] + threat.hidden
        for i, belief, timer in entries:
            if timer <= 0:
                continue   # Ordinary danger is already charged by navigation.
            slack = timer - PowerClock.moves_before(self.agent.index, i, exit_eta)
            if slack >= self.config.power_margin:
                continue
            blocking_mass = sum(prob for p, prob in belief.items()
                                if self.map.distance(p, exit_point) < exit_eta)
            penalty += self.config.power_expiry_weight * blocking_mass * min(8, self.config.power_margin - slack)
        return penalty

    def select(self, state, pos, threat, routes, mode, target, food):
        self.route_override, self.decision = None, None
        agent, config = self.agent, self.config
        me = state.get_agent_state(agent.index)
        caps = agent.get_capsules(state)
        if not caps or not config.capsules or not config.advanced_capsules:
            return mode, target
        if agent.get_score(state) > 0 and state.data.timeleft < config.endgame_moves and me.num_carrying:
            home = min(self.map.border, key=lambda p: routes[0].get(p, INF), default=pos)
            return 'RETURN_HOME', home
        if not self.active(threat, routes):
            if mode == 'SEEK_CAPSULE' and target in caps:
                if any(q == target and self.map.distance(state.get_initial_agent_position(i), target) <= 1 for i, q, _ in threat.visible):
                    home = min(self.map.border, key=lambda p: routes[0].get(p, INF), default=pos)
                    return 'RETURN_HOME' if me.num_carrying else 'ESCAPE', home
                eta = routes[1].get(target, INF)
                self.decision = dict(capsule=target, travel=eta, legacy=True,
                                     arrival_clock=state.data.timeleft - state.get_num_agents() * (max(1, eta) - 1) - 1)
            return mode, target
        turns = (state.data.timeleft - 1) // state.get_num_agents() + 1
        score = agent.get_score(state)
        if score > 0 and state.data.timeleft < config.endgame_moves:
            if me.num_carrying:
                home = min(self.map.border, key=lambda p: routes[0].get(p, INF), default=pos)
                return 'RETURN_HOME', home
            return mode, target   # A deposited lead is worth more than new exposure.
        mate = next(i for i in agent.team.indices if i != agent.index)
        mate_state = state.get_agent_state(mate)
        intention = agent.team.intentions.get(mate)
        baseline_eta = routes[1].get(target, INF)
        target_pressure = threat.risk(target, baseline_eta) if target in self.map.graph else 0.0
        own_pressure = threat.risk(pos)
        if mode in ('RETURN_HOME', 'ESCAPE'):
            target_pressure = max(target_pressure, threat.risk(pos),
                threat.risk((self.map.middle if self.map.red else self.map.middle - 1, target[1]), max(1, baseline_eta - 1)))
            if config.capsule_rush and agent.team.opponent_rush:
                target_pressure = max(target_pressure,
                    max((threat.risk(b, routes[1].get(b, 0)) for b in self.map.enemy_border), default=0))
        pressure = max(own_pressure, min(4, target_pressure))
        mate_pressure = threat.risk(nearest_point(mate_state.get_position())) if mate_state.is_pacman and mate_state.get_position() is not None else 0
        # If a short return has no immediate intercept, deposit the valuable
        # load instead of making a speculative resource detour. This uses actual
        # next-move reachability, not the broad spatial danger gradient alone.
        if mode == 'RETURN_HOME' and baseline_eta <= 2 and mate_pressure < 1:
            action = routes[2].get(target)
            next_pos = self.map.actions.get(pos, {}).get(action, pos)
            blockers = any(not self.map.is_home(q) and timer <= 1 and self.map.distance(q, next_pos) <= 1
                           for _, q, timer in threat.visible)
            hidden = sum(prob for _, belief, timer in threat.hidden if timer <= 1
                         for q, prob in belief.items() if not self.map.is_home(q) and self.map.distance(q, next_pos) <= 1)
            if not blockers and hidden < 0.2:
                return mode, target
        legacy = target if mode == 'SEEK_CAPSULE' and target in caps else None
        if legacy is not None and any(q == legacy and self.map.distance(state.get_initial_agent_position(i), legacy) <= 1
                                      for i, q, _ in threat.visible):
            legacy = None
            target = min(self.map.border, key=lambda p: routes[0].get(p, INF), default=pos)
            mode = 'RETURN_HOME' if me.num_carrying else 'ESCAPE'
        best_gain, selected, selected_route = config.capsule_min_gain, None, None
        for cap in caps:
            direct = self.map.distance(pos, cap)
            if direct + self.map.home_distance.get(cap, INF) + 3 >= turns:
                continue
            if intention and intention.get('capsule') == cap and state.data.timeleft >= intention['clock'] - 12:
                # One teammate consumes; the other spends the same interval on food.
                mate_eta = self.map.distance(mate_state.get_position(), cap)
                if (mate_eta, mate) < (direct, agent.index):
                    continue
            # Do not plan to eat a defender into an immediately dangerous spawn.
            if any(q == cap and self.map.distance(state.get_initial_agent_position(i), cap) <= 1
                   for i, q, _ in threat.visible):
                continue
            route = self.approach(state, pos, cap, threat, me.num_carrying)
            if route is None:
                continue
            d = route['steps']
            budget = min(40, turns - d)
            yield_food = self.harvest_budget(state, cap, food, budget)
            if not yield_food and not me.num_carrying and not mate_state.num_carrying:
                continue
            projected_timers = [PowerClock.remaining(state.get_agent_state(i).scared_timer,
                                agent.index, i, d) for i in agent.get_opponents(state)]
            need_window = self.map.home_distance.get(cap, INF) + min(10, yield_food * 2) + config.power_margin
            if min(projected_timers, default=0) >= need_window:
                continue  # Resetting a healthy interval would waste the resource.
            cap_food = min((self.map.distance(cap, f) for f in food), default=0)
            if mode in ('RETURN_HOME', 'ESCAPE'):
                detour = d + self.map.home_distance.get(cap, INF) - baseline_eta
            else:
                detour = d + cap_food - baseline_eta
            prefix_risk = max(0, route['cost'] - d)
            cluster_pressure = max((threat.risk(f, d + self.map.distance(cap, f)) for f in food
                                    if self.map.distance(cap, f) <= config.capsule_food_radius), default=0)
            pressure_here = max(pressure, min(4, cluster_pressure))
            protected = me.num_carrying * min(1, pressure_here / 2)
            ally = min(5, mate_state.num_carrying) * min(1, mate_pressure / 2)
            ally += 1.5 if mate_state.is_pacman and yield_food >= 3 else 0
            opened_food = yield_food * min(1, pressure_here / 2)
            gain = (config.capsule_cargo_value * protected + config.capsule_food_value * opened_food
                    + config.capsule_team_value * ally + 2 * pressure_here
                    - max(0, detour) - config.capsule_route_risk * prefix_risk
                    - config.capsule_resource_cost)
            if cap == agent.memory.target and agent.memory.mode == 'SEEK_CAPSULE':
                gain += config.target_commitment
            if legacy is not None and cap != legacy:
                gain -= config.target_commitment
            if gain > best_gain:
                best_gain, selected, selected_route = gain, cap, route
                self.decision = dict(capsule=cap, gain=gain, travel=d, yield_food=yield_food,
                                     projected_timers=projected_timers, prefix_risk=prefix_risk,
                                     arrival_clock=state.data.timeleft - state.get_num_agents() * (max(1, d) - 1) - 1)
        if selected is None and legacy is not None:
            eta = routes[1].get(legacy, INF)
            if eta + self.map.home_distance.get(legacy, INF) + 3 < turns:
                self.decision = dict(capsule=legacy, travel=eta, legacy=True,
                                     arrival_clock=state.data.timeleft - state.get_num_agents() * (max(1, eta) - 1) - 1)
                return 'SEEK_CAPSULE', legacy
        if selected is not None:
            costs, length, first = (dict(part) for part in routes)
            costs[selected], length[selected] = selected_route['cost'], selected_route['steps']
            first[selected] = selected_route['path'][0][0] if selected_route['path'] else Directions.STOP
            self.route_override = (costs, length, first)
            return 'SEEK_CAPSULE', selected
        return mode, target

    def defer_unneeded_pickup(self, state, pos, target, routes, threat, mode):
        """Preserve a capsule if a short safe alternative uses an existing window."""
        if not self.active(threat, routes) or mode not in ('COLLECT_FOOD', 'EXPLOIT'):
            return routes
        first = routes[2].get(target)
        q = self.map.actions.get(pos, {}).get(first, pos)
        if q not in self.agent.get_capsules(state) or q == target:
            return routes
        extra_food = 0
        if mode in ('COLLECT_FOOD', 'EXPLOIT'):
            nearby = sum(self.map.distance(target, f) <= 5 for f in self.agent.get_food(state).as_list())
            extra_food = min(10, max(0, nearby - 1) * 2)
        required = routes[1].get(target, INF) + extra_food + self.map.home_distance.get(target, INF) + self.config.power_margin
        if min((state.get_agent_state(i).scared_timer for i in self.agent.get_opponents(state)), default=0) < required:
            return routes
        cap_set = frozenset(self.agent.get_capsules(state))
        allowed = frozenset(self.map.nodes) - cap_set
        avoiding = self.map.multi_distance((target,), allowed=allowed)
        direct = self.map.distance(pos, target)
        alternatives = [(1 + avoiding[r], a) for a, r in self.map.actions[pos].items()
                        if r in avoiding and r not in cap_set and not self.map.is_home(r) and state.has_food(*r)
                        and threat.risk(r, 1) < 0.5
                        and 1 + avoiding[r] <= direct + self.config.capsule_delay_detour]
        if not alternatives:
            return routes  # A capsule that is the only useful passage cannot be deferred.
        actual_steps, alternative = min(alternatives)
        if min((state.get_agent_state(i).scared_timer for i in self.agent.get_opponents(state)), default=0) < actual_steps + extra_food + self.map.home_distance.get(target, INF) + self.config.power_margin:
            return routes
        costs, length, firsts = (dict(part) for part in routes)
        firsts[target], length[target] = alternative, actual_steps
        return costs, length, firsts



class TargetSelector:
    def __init__(self, agent):
        self.agent, self.map, self.config = agent, agent.map, agent.team.config
        self.power = CapsuleStrategy(agent)

    def return_target(self, costs):
        return min(self.map.border, key=lambda p: (costs.get(p, INF), p), default=self.agent.start)

    def offense(self, state, pos, threat, routes, role):
        agent, graph = self.agent, self.map
        costs, lengths, _ = routes
        me = state.get_agent_state(agent.index)
        carry = me.num_carrying
        food = agent.get_food(state).as_list()
        capsules = agent.get_capsules(state) if self.config.capsules else []
        home = self.return_target(costs)
        home_steps = lengths.get(home, INF)
        score, turns = agent.get_score(state), state.data.timeleft / state.get_num_agents()
        nearest_ghost = threat.nearest(pos)
        danger = threat.risk(pos)
        # Marginal value of another pellet falls as a valuable load becomes
        # exposed. Long return distances permit larger safe harvesting trips.
        load_limit = max(4, min(12, 4 + graph.home_distance.get(pos, 0) // 3))
        if nearest_ghost < 7:
            load_limit = max(2, load_limit - (7 - nearest_ghost))
        if score > 0 and state.data.timeleft < self.config.endgame_moves:
            load_limit = 1
        if score < 0 and turns < 65:
            load_limit = max(load_limit, min(14, 1 - score))
        teammate = next(i for i in agent.team.indices if i != agent.index)
        mate_intent = agent.team.intentions.get(teammate)
        returned = sum(state.get_agent_state(i).num_returned for i in agent.team.indices)
        # The engine's early-win threshold is total initial food / 2 - 2.
        win_load = agent.food_to_win - returned
        bank = carry and (carry >= load_limit or turns <= home_steps + 4 or
                          carry >= win_load or len(food) <= 2 or
                          (nearest_ghost <= 4 and carry >= 2) or
                          (danger > 1.7 and carry >= 3))
        if self.power.active(threat, routes) and carry >= 2 and me.is_pacman:
            scared = [state.get_agent_state(i).scared_timer for i in agent.get_opponents(state)
                      if state.get_agent_state(i).scared_timer > 0]
            if scared and min(scared) <= home_steps + self.config.power_margin:
                if threat.nearest(pos, home_steps) <= home_steps + 2:
                    bank = True
        if carry and agent.memory.mode == 'RETURN_HOME' and me.is_pacman:
            bank = True
        if bank:
            mode, target = 'RETURN_HOME', home
        else:
            best, target = -INF, None
            for f in food:
                d = lengths.get(f, INF)
                if d >= INF or turns <= d + graph.home_distance.get(f, INF) + 2:
                    continue
                density = sum(1 / (1 + graph.distance(f, q)) for q in food if graph.distance(f, q) <= 5)
                utility = (self.config.cluster_reward * density - costs.get(f, INF)
                           - self.config.return_cost * graph.home_distance.get(f, INF)
                           - threat.trap_risk(f, d) - (self.power.expiry_penalty(state, f, d, threat) if self.config.capsule_rush and self.agent.team.opponent_rush else 0))
                if role == 'RAID':
                    utility -= 1.2 * max(0, graph.home_distance.get(f, 0) - 5)
                if mate_intent and state.data.timeleft >= mate_intent['clock'] - 12 and mate_intent['mode'] in ('COLLECT_FOOD', 'EXPLOIT', 'RAID'):
                    distance = graph.distance(f, mate_intent['target'])
                    utility -= max(0, 7 - distance) * 1.4
                    if distance == 0:
                        utility -= 12
                if f == agent.memory.target:
                    utility += self.config.target_commitment
                if utility > best:
                    best, target = utility, f
            mode = 'EXPLOIT' if any(t > 8 for _, _, t in threat.visible) else 'COLLECT_FOOD'
            if target is None:
                target, mode = home, 'RETURN_HOME' if carry else 'PATROL'
        # A capsule is an investment in survival/harvesting, not an automatic
        # objective. Avoid consuming while all enemy defenders remain scared.
        active = any(state.get_agent_state(i).scared_timer < 8 for i in agent.get_opponents(state))
        if capsules and active and not self.power.active(threat, routes):
            for cap in capsules:
                d = lengths.get(cap, INF)
                if d >= INF or d > min(16, turns - 3):
                    continue
                ghost_cap = min((graph.distance(q, cap) for _, q, timer in threat.visible
                                 if timer <= d + 1 and not graph.is_home(q)), default=INF)
                # If the defender already controls the capsule square, pursuing
                # it is still handled by tactical search but rarely profitable.
                available = ghost_cap > d - 1 or graph.distance(pos, cap) <= 1
                benefit = 3 + min(12, carry) + max(0, 7 - nearest_ghost) * 2
                benefit += 3 if state.get_agent_state(teammate).is_pacman else 0
                if available and costs.get(cap, INF) < benefit and (nearest_ghost < 7 or carry >= 5):
                    target, mode = cap, 'SEEK_CAPSULE'
        if nearest_ghost <= 2 and me.is_pacman and mode not in ('SEEK_CAPSULE', 'RETURN_HOME'):
            if graph.distance(pos, home) <= 6 or carry:
                target, mode = home, 'ESCAPE'
        # Escaping with a tiny load can become a perpetual two-square dance.
        # Commit to a safe different area/capsule after verified lack of progress;
        # valuable loads retain their banking objective unless a capsule helps.
        memory = agent.memory
        preserve_lead = score > 0 and state.data.timeleft < self.config.endgame_moves
        if memory.stalled and memory.turns >= memory.recovery_until and not preserve_lead:
            alternatives = [c for c in capsules if c in costs and graph.distance(pos, c) <= 35]
            if carry <= 2:
                alternatives += [f for f in food if f in costs and threat.nearest(f, lengths.get(f, 0)) >= 5
                                 and graph.distance(pos, f) <= 35 and f != memory.target]
            if alternatives:
                def recovery_cost(q):
                    return (costs[q] + threat.trap_risk(q, lengths[q])
                            - (12 if q in capsules else 0)
                            - min(12, threat.nearest(q, lengths[q])) * 0.7)
                memory.recovery_target = min(alternatives, key=lambda q: (recovery_cost(q), q))
                memory.recovery_until = memory.turns + self.config.recovery_turns
                memory.recoveries += 1
                memory.history.clear()
        if memory.turns < memory.recovery_until and memory.recovery_target in food + capsules and not preserve_lead:
            candidate = memory.recovery_target
            # Recheck safety every turn; a commitment never licenses a lethal
            # step and the tactical controller still examines close defenders.
            if turns > lengths.get(candidate, INF) + graph.home_distance.get(candidate, INF) + 3:
                target = candidate
                mode = 'SEEK_CAPSULE' if candidate in capsules else 'COLLECT_FOOD'
        if self.config.advanced_capsules:
            mode, target = self.power.select(state, pos, threat, routes, mode, target, food)
        return mode, target

    def defense(self, state, pos, threat, routes):
        agent, graph = self.agent, self.map
        costs, _, _ = routes
        me = state.get_agent_state(agent.index)
        visible = [(i, state.get_agent_state(i)) for i in agent.get_opponents(state)
                   if state.get_agent_state(i).is_pacman and state.get_agent_position(i) is not None]
        teammate = next(i for i in agent.team.indices if i != agent.index)
        mate_intent = agent.team.intentions.get(teammate)
        if visible:
            def priority(item):
                i, enemy = item
                duplicate = 7 if mate_intent and mate_intent.get('enemy') == i and len(visible) > 1 else 0
                return graph.distance(pos, enemy.get_position()) - 2 * enemy.num_carrying + duplicate
            i, enemy = min(visible, key=priority)
            p = nearest_point(enemy.get_position())
            # Intercept a short predicted food/exit route, rather than camping
            # at any square on a long hypothetical return route. A harvesting
            # invader can otherwise empty the map while we guard the wrong exit.
            defended_food = agent.get_food_you_are_defending(state).as_list()
            near_food = sorted(defended_food, key=lambda f: graph.distance(p, f))[:3]
            exits = sorted(graph.border, key=lambda b: graph.distance(p, b))[:2]
            escape_distance = min((graph.distance(p, b) for b in exits), default=INF)
            destinations = near_food + (exits if enemy.num_carrying >= 3 and escape_distance <= 7 else [])
            target, best = p, graph.distance(pos, p)
            for destination in destinations:
                route_pos = p
                for enemy_steps in range(min(6, graph.distance(p, destination)) + 1):
                    my_steps = graph.distance(pos, route_pos)
                    if my_steps <= enemy_steps and graph.is_home(route_pos):
                        # Prefer achievable interceptions close to the enemy.
                        # Waiting at a crossing is valuable only near a deposit.
                        value = my_steps + 0.9 * enemy_steps - 1.5
                        if route_pos == pos and enemy_steps > 2:
                            value += 4
                        if value < best:
                            target, best = route_pos, value
                    if route_pos == destination:
                        break
                    action = graph.step_toward(route_pos, destination)
                    if action == Directions.STOP:
                        break
                    route_pos = graph.actions[route_pos][action]
            gate = graph.leaf_gate.get(p)
            if gate is not None and graph.distance(pos, gate) <= graph.distance(p, gate):
                target = p  # Walk into the pocket while controlling its exit.
            if me.scared_timer > graph.distance(pos, target) + 1:
                # Shadow at a spacing of 3 squares and position to capture once
                # the timer expires. Risk-aware paths avoid immediate contact.
                choices = [q for q in graph.home if 3 <= graph.distance(q, p) <= 5]
                target = min(choices, key=lambda q: costs.get(q, INF) + 0.5 * graph.home_distance.get(q, 0), default=pos)
                return 'SHADOW', target, i
            return 'INTERCEPT', target, i
        if agent.team.incidents:
            candidates = []
            for p, clock in agent.team.incidents:
                age = (clock - state.data.timeleft) / state.get_num_agents()
                if graph.distance(pos, p) <= 1 and age > 2:
                    continue
                candidates.append((costs.get(p, INF) + 0.7 * age, p))
            if candidates:
                return 'INVESTIGATE', min(candidates)[1], None
        hidden = []
        if self.config.tracking:
            for i in agent.get_opponents(state):
                if state.get_agent_state(i).is_pacman:
                    belief = agent.team.tracker.beliefs.get(i, {})
                    if belief:
                        p = max(belief, key=belief.get)
                        # Investigate a likely area; do not assert an exact chase.
                        hidden.append((costs.get(p, INF) - 8 * belief[p], p, i))
        if hidden:
            _, p, i = min(hidden)
            return 'INVESTIGATE', p, i
        food = agent.get_food_you_are_defending(state).as_list()
        candidates = list(graph.border)
        # Guard a food-weighted crossing: high coverage with short access to
        # defended food. Independent second defender covers another crossing.
        def patrol_cost(p):
            coverage = sum(1.0 / (graph.distance(p, f) + 2) for f in food)
            duplicate = max(0, 6 - graph.distance(p, mate_intent['target'])) if mate_intent and mate_intent['mode'] in ('PATROL', 'INTERCEPT') else 0
            return 0.2 * costs.get(p, INF) - 3 * coverage + duplicate
        target = min(candidates, key=lambda p: (patrol_cost(p), p), default=pos)
        return 'PATROL', target, None


class TacticalController:
    """Bounded adversarial position search in the verified cyclic turn order.

    Only visible opponents participate. Enemy responses include legal graph
    moves and Stop. Roles, collision-before-timer-decrement and capsule effects
    match the engine. Teammate moves are omitted, giving conservative survival.
    """
    def __init__(self, agent):
        self.agent, self.map, self.config = agent, agent.map, agent.team.config

    def choose(self, state, pos, goal, mode, threat, routes, legal):
        costs, _, first = routes
        intended = first.get(goal)
        if intended not in legal:
            intended = min(legal, key=lambda a: self.map.distance(self.map.actions.get(pos, {}).get(a, pos), goal))
        me = state.get_agent_state(self.agent.index)
        if mode == 'INTERCEPT' and not me.is_pacman and me.scared_timer == 0:
            for action in legal:
                q = self.map.actions.get(pos, {}).get(action, pos)
                if any(q == enemy_pos and self.map.is_home(enemy_pos)
                       for _, enemy_pos, _ in threat.visible):
                    return action   # Collision occurs before the enemy can move.
        # Position minimax is for imminent survival, not ordinary pursuit. Far
        # enemies and unscared defenders use the committed weighted route.
        defended_capsules = frozenset(self.agent.get_capsules_you_are_defending(state))
        def capsule_danger(enemy_pos):
            return any((cap == pos or cap in self.map.graph[pos])
                       and self.map.distance(enemy_pos, cap) <= 2 for cap in defended_capsules)
        relevant = [(i, q, timer) for i, q, timer in threat.visible
                    if self.map.distance(pos, q) <= 4 and
                    (threat.dangerous(pos, q, timer, 0) or threat.dangerous(pos, q, timer, 3)
                     or threat.transition_danger(pos, q, timer, 2) or capsule_danger(q))]
        # Avoid a reverse solely to break repetition when it would retreat from
        # an actual threat. Loop penalties apply to equal route progress later.
        if not self.config.tactics or not relevant:
            return self._avoid_loop(pos, goal, intended, legal, threat, mode)
        relevant.sort(key=lambda e: (e[0] - self.agent.index) % state.get_num_agents())
        capsules = frozenset(self.agent.get_capsules(state)) | defended_capsules
        food = frozenset(self.agent.get_food(state).as_list())
        carry = state.get_agent_state(self.agent.index).num_carrying
        own_timer = state.get_agent_state(self.agent.index).scared_timer
        self.deadline = perf_counter() + self.config.tactical_seconds
        self.nodes = 0
        memo = {}
        def terminal(p, enemies, timer):
            for _, q, scared in enemies:
                if p != q:
                    continue
                if not self.map.is_home(p) and not self.map.is_home(q) and scared == 0:
                    return -1200 - 80 * carry
                if self.map.is_home(p) and self.map.is_home(q) and timer > 0:
                    return -1000
            return None

        def value(p, enemies, timer, depth, caps, gained, banked):
            dead = terminal(p, enemies, timer)
            if dead is not None:
                return dead
            d = self.map.distance(p, goal)
            result = -2.8 * d + 5 * gained + (40 + 10 * carry if banked else 0)
            for _, q, scared in enemies:
                dist = self.map.distance(p, q)
                if not self.map.is_home(p) and not self.map.is_home(q) and scared <= depth + 1:
                    result -= 22 / (dist + 0.6)
                    gate = self.map.trap_gate.get(p)
                    if gate is not None and self.map.distance(q, gate) <= self.map.distance(p, gate) + 1:
                        result -= 12 + self.map.trap_depth.get(p, 0) * 3
                elif self.map.is_home(p) and self.map.is_home(q):
                    if timer:
                        result -= 20 / (dist + 0.6)
                    elif mode == 'INTERCEPT':
                        result -= 3 * dist
            result -= 0.8 * self.agent.memory.history.count(p)
            return result

        def search(p, enemies, timer, depth, caps, gained, banked):
            self.nodes += 1
            if depth == 0 or self.nodes >= self.config.tactical_nodes or perf_counter() > self.deadline:
                return value(p, enemies, timer, depth, caps, gained, banked)
            key = (p, enemies, timer, depth, caps, gained, banked)
            if key in memo:
                return memo[key]
            best = -INF
            choices = list(self.map.graph[p]) + [p]
            if mode in ('PATROL', 'INTERCEPT', 'INVESTIGATE', 'SHADOW') and self.map.is_home(p):
                choices = [q for q in choices if self.map.is_home(q)]
            for q in choices:
                result = our_move(q, enemies, timer, depth, caps, gained, banked)
                best = max(best, result)
            memo[key] = best
            return best

        def responses(p, enemies, timer, depth, caps, gained, banked, k=0):
            dead = terminal(p, enemies, timer)
            if dead is not None:
                return dead
            if k == len(enemies):
                return search(p, enemies, timer, depth - 1, caps, gained, banked)
            i, q, scared = enemies[k]
            # Capture a visible vulnerable enemy and legally reset it to spawn.
            if p == q and ((self.map.is_home(p) and timer == 0) or
                           (not self.map.is_home(p) and scared > 0)):
                spawn = state.get_initial_agent_position(i)
                changed = enemies[:k] + ((i, spawn, 0),) + enemies[k + 1:]
                enemies = changed
                i, q, scared = enemies[k]
            worst = INF
            options = list(self.map.graph[q]) + [q]
            # Full responses are retained for a single enemy. With two, keep
            # three dangerous responses per enemy to bound the branching factor.
            if len(enemies) > 1:
                options.sort(key=lambda v: (self.map.distance(v, p), self.map.distance(v, goal), v))
                options = options[:3]
            for r in options:
                response_caps, response_timer = caps, timer
                if r in caps and self.map.is_home(r):
                    response_caps = caps - {r}
                    response_timer = 40
                changed = enemies[:k] + ((i, r, scared),) + enemies[k + 1:]
                dead = terminal(p, changed, response_timer)
                if dead is not None:
                    return dead
                if r == p and ((self.map.is_home(p) and response_timer == 0) or
                               (not self.map.is_home(p) and scared > 0)):
                    r, scared = state.get_initial_agent_position(i), 0
                changed = enemies[:k] + ((i, r, max(0, scared - 1)),) + enemies[k + 1:]
                score = responses(p, changed, response_timer, depth, response_caps, gained, banked, k + 1)
                worst = min(worst, score)
                if self.nodes >= self.config.tactical_nodes or perf_counter() > self.deadline:
                    break
            return worst

        def our_move(q, enemies, timer, depth, caps, gained, banked):
            if carry > 0 and self.map.is_home(q):
                returned = sum(state.get_agent_state(i).num_returned for i in self.agent.team.indices)
                if returned + carry >= self.agent.food_to_win or state.data.timeleft == 1:
                    return 5000 + 50 * depth + 20 * carry
            consumed = q in caps and not self.map.is_home(q)
            if consumed:
                enemies = tuple((i, r, 40) for i, r, _ in enemies)
                caps = caps - {q}
                gained += 3
            dead = terminal(q, enemies, timer)
            if dead is not None:
                return dead
            banked = banked or (carry > 0 and self.map.is_home(q))
            # Only first-ply food reward avoids inventing repeated collection.
            gained += int(q in food and depth == self.config.tactical_depth)
            return responses(q, enemies, max(0, timer - 1), depth, caps, gained, banked)

        evaluations = []
        # Evaluate all actions with a shallow complete search before deeper
        # work; a budget exhaustion cannot leave one action unevaluated.
        actions = [a for a in legal if a == Directions.STOP or a in self.map.actions[pos]]
        for a in actions:
            q = self.map.actions[pos].get(a, pos)
            enemies = tuple(relevant)
            dead = terminal(q, tuple((i, r, 40 if q in capsules and not self.map.is_home(q) else t) for i, r, t in enemies), own_timer)
            base = dead if dead is not None else value(q, enemies, own_timer, 1, capsules, int(q in food), carry > 0 and self.map.is_home(q))
            evaluations.append([a, base])
        # Budget is divided per root action so root order has little influence.
        overall_deadline = self.deadline
        for j, (a, _) in enumerate(evaluations):
            self.nodes = 0
            self.deadline = min(overall_deadline, perf_counter() + self.config.tactical_seconds / max(1, len(evaluations)))
            q = self.map.actions[pos].get(a, pos)
            evaluations[j][1] = our_move(q, tuple(relevant), own_timer,
                                         self.config.tactical_depth, capsules, 0, False)
        return max(evaluations, key=lambda item: (item[1] + (1.2 if item[0] == intended else 0), item[0] != Directions.STOP))[0]

    def _avoid_loop(self, pos, goal, intended, legal, threat, mode):
        history = self.agent.memory.history
        if len(history) < 6 or history.count(pos) < 3 or pos == goal:
            return intended
        # A weighted route occasionally creates a boundary oscillation as a
        # ghost follows. Penalize repeats without overruling lethal-square risk.
        choices = []
        for a in legal:
            q = self.map.actions.get(pos, {}).get(a, pos)
            if mode in ('PATROL', 'INTERCEPT', 'INVESTIGATE', 'SHADOW') and self.map.is_home(pos) and not self.map.is_home(q):
                continue
            score = (self.map.distance(q, goal) + 2.0 * history.count(q)
                     + 5 * threat.risk(q, 1) + (1 if a == Directions.STOP else 0))
            choices.append((score, a))
        return min(choices)[1]


class StrategicAgent(CaptureAgent):
    def __init__(self, index, team=None):
        super().__init__(index)
        self.team = team or TeamCoordinator((index, (index + 2) % 4), EvaluationConfig())
        self.memory = AgentMemory()
        self.start = None
        self.metrics = {'decision_seconds': [], 'initialization_seconds': 0.0, 'fallbacks': 0}

    def register_initial_state(self, game_state):
        began = perf_counter()
        self.red = game_state.is_on_red_team(self.index)
        self.register_team(self.get_team(game_state))
        self.start = game_state.get_initial_agent_position(self.index)
        # Our own BFS cache replaces the framework's slower all-pairs UCS.
        # No hidden initial coordinates are stored: only public spawn positions.
        self.team.initialize(game_state, self.red, self.get_opponents(game_state))
        self.map = self.team.map
        self.planner = PathPlanner(self.map)
        self.selector = TargetSelector(self)
        self.tactics = TacticalController(self)
        self.memory = AgentMemory()
        self.food_to_win = game_state.get_red_food().count() / 2 + game_state.get_blue_food().count() / 2 - 2
        self.metrics = {'decision_seconds': [], 'initialization_seconds': perf_counter() - began, 'fallbacks': 0}

    def get_maze_distance(self, pos1, pos2):
        return self.map.distance(pos1, pos2)

    def choose_action(self, game_state):
        began = perf_counter()
        legal = game_state.get_legal_actions(self.index)
        if not legal:
            return Directions.STOP
        position = game_state.get_agent_state(self.index).get_position()
        if position is None:
            self.metrics['fallbacks'] += 1
            return Directions.STOP if Directions.STOP in legal else legal[0]
        if position != nearest_point(position):
            return legal[0]
        pos = nearest_point(position)
        if pos not in self.map.graph:
            self.metrics['fallbacks'] += 1
            return Directions.STOP if Directions.STOP in legal else legal[0]
        me = game_state.get_agent_state(self.index)
        if me.num_carrying != self.memory.last_carry or me.num_returned != self.memory.last_returned:
            self.memory.progress_turn = self.memory.turns
        self.memory.stalled = (self.memory.turns - self.memory.progress_turn >= self.team.config.stall_turns
                               and len(self.memory.history) >= 8 and len(set(self.memory.history)) <= 4)
        role = self.team.update(self, game_state)
        if self.memory.last_position is not None and self.map.distance(pos, self.memory.last_position) > 2:
            self.memory.history.clear()
            self.memory.target = None
            self.memory.mode = 'ATTACK'
            self.memory.recovery_until = 0
            self.memory.progress_turn = self.memory.turns
        threat = ThreatEstimator(self, game_state, pos)
        # A defender carrying food banks it before changing responsibilities.
        defending = role == 'DEFEND' and not me.is_pacman
        routes = self.planner.routes(pos, threat, me.num_carrying, defend=defending)
        enemy = None
        self.selector.power.route_override = None
        self.selector.power.decision = None
        if role == 'DEFEND' and (not me.is_pacman or not me.num_carrying):
            mode, target, enemy = self.selector.defense(game_state, pos, threat, routes)
        else:
            mode, target = self.selector.offense(game_state, pos, threat, routes, role)
        if self.selector.power.route_override is not None:
            routes = self.selector.power.route_override
        routes = self.selector.power.defer_unneeded_pickup(game_state, pos, target, routes, threat, mode)
        if target not in routes[0] or routes[0].get(target, INF) >= INF:
            target = min((p for p in self.map.border if p in routes[0]),
                         key=lambda p: routes[0][p], default=pos)
        winning_action = None
        if me.is_pacman and me.num_carrying > 0:
            returned = sum(game_state.get_agent_state(i).num_returned for i in self.team.indices)
            if returned + me.num_carrying >= self.food_to_win or game_state.data.timeleft == 1:
                winning_action = next((a for a in legal if a in self.map.actions[pos]
                                       and self.map.is_home(self.map.actions[pos][a])), None)
        relay_action = None if winning_action is not None else self.selector.power.team_winning_action(game_state, pos, legal)
        if winning_action is not None:
            action = winning_action
            mode, target = 'RETURN_HOME', self.map.actions[pos][action]
        elif relay_action is not None:
            action = relay_action
            mode, target = 'SEEK_CAPSULE', self.map.actions[pos].get(action, pos)
        else:
            action = self.tactics.choose(game_state, pos, target, mode, threat, routes, legal)
        if action not in legal:
            self.metrics['fallbacks'] += 1
            action = Directions.STOP if Directions.STOP in legal else legal[0]
        self.memory.mode, self.memory.target = mode, target
        self.memory.history.append(pos)
        self.memory.last_position, self.memory.last_carry = pos, me.num_carrying
        self.memory.last_returned = me.num_returned
        self.memory.turns += 1
        self.team.intentions[self.index] = {'mode': mode, 'target': target, 'enemy': enemy,
                                           'clock': game_state.data.timeleft, 'role': role}
        if self.selector.power.decision:
            self.team.intentions[self.index].update(self.selector.power.decision)
        self.metrics['decision_seconds'].append(perf_counter() - began)
        return action
