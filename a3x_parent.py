import model
from ctflab.engine.team_factory import build_team
from ctflab.learning.target_net import net_from
from ctflab.agents.base import TeamSpec
from ctflab.agents.compositions import TARGET_GUARDS
from ctflab.agents.skills.target_agent import NetScorer, TargetAgent
from cmdp_def import DefensiveTargetAgent
from cmdp_def.scared import ScaredTargetAgent

NET = net_from(model)
def member():
    return TargetAgent(lambda: NetScorer(NET), TARGET_GUARDS)

SPEC = TeamSpec("champ1_full", "AI-2 full mode", (member, member))


def option(value):
    if value is True or value == "true":
        return True
    if value is False or value == "false":
        return False
    raise ValueError("Expected a boolean defense option")


def create_team(first_index, second_index, is_red, *, exit_hold, capture_commit, active_intercept="off", scared_policy="off"):
    exit_hold, capture_commit = option(exit_hold), option(capture_commit)
    if active_intercept not in ("off", "w", "wh"):
        raise ValueError("Invalid active interception option")
    if active_intercept != "off" and (not exit_hold or capture_commit):
        raise ValueError("Active interception requires exit hold and disables capture commitment")
    if scared_policy not in ("off", "survive", "survive_ambush"):
        raise ValueError("Invalid scared policy")
    if scared_policy != "off" and active_intercept != "wh":
        raise ValueError("CW requires AI1 interception options")
    if not exit_hold and not capture_commit:
        return build_team(SPEC, first_index, second_index, is_red)

    def defensive_member():
        factory = DefensiveTargetAgent if scared_policy == "off" else ScaredTargetAgent
        options = {} if scared_policy == "off" else {"scared_policy": scared_policy}
        return factory(lambda: NetScorer(NET), TARGET_GUARDS,
                                    exit_hold=exit_hold, capture_commit=capture_commit,
                                    active_intercept=active_intercept, **options)

    spec = TeamSpec(SPEC.name, SPEC.description, (defensive_member, defensive_member))
    return build_team(spec, first_index, second_index, is_red)

from cw_learner import dispatch
create_team = dispatch(create_team, NET)
