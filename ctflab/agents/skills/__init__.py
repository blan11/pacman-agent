"""Reusable, strategy-parameterised behaviours shared by the reference teams (ADR-0011).

- situation: per-turn view of one agent (team tracker update, beliefs, safety fields, actions).
- offense:   food raiding with a worst-case survival floor, banking, capsules, loop avoidance.
- defense:   invader interception, belief-guided patrols and coverage posts.

Team policies (ctflab.agents.teams.*) compose these with their own parameters and decision rules;
policies never import each other.
"""
