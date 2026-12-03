from __future__ import annotations

from a3x_parent import create_team as create_parent

MECHANISMS = frozenset(('CO',))


def create_team(first_index, second_index, is_red, **options):
    agents = create_parent(first_index, second_index, is_red, **options)
    if MECHANISMS:
        from a3x_policy import A3XPolicy
        for agent in agents:
            agent.policy = A3XPolicy(MECHANISMS)
    return agents
