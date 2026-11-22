"""Opponent tracking from legitimate observations only.

Policies depend on the `OpponentTracker` protocol and `EnemyBelief`, never on a concrete tracker:
    tracker.update(observation)        # call on every own turn (a team can share one tracker)
    belief = tracker.belief(enemy_index)
    belief.danger_probability(graph, my_position, radius)

Implementations: `ExactTracker` (Bayes filter over cells) and `LastSeenTracker` (simple baseline).
The choice between them is recorded in docs/decisions (Phase 2b spike).
"""

from __future__ import annotations

from ctflab.perception.belief import EnemyBelief, OpponentTracker
from ctflab.perception.trackers import ExactTracker, LastSeenTracker, agents_moved_between

__all__ = ["EnemyBelief", "ExactTracker", "LastSeenTracker", "OpponentTracker", "agents_moved_between"]
