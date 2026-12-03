from __future__ import annotations

"""AI1-SA: the frozen CMDP-731103-CW team with its registered CW1 options as defaults (the runner passes none)."""
import ai1sa_team


def create_team(first_index, second_index, is_red, **options):
    if options:
        raise ValueError("AI1-SA takes no runner options")
    return ai1sa_team.create_team(first_index, second_index, is_red, exit_hold=True, capture_commit=False,
                                  active_intercept="wh", scared_policy="survive_ambush")
