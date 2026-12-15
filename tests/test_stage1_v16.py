"""V16 CPU/config regression tests. No policy simulation."""
import torch
import pytest
from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import effective_stop_command
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v16 import S10Stage1DriveV16EnvCfg,S10Stage1WalkV16EnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v15 import S10Stage1DriveV15EnvCfg
from s10_locomotion.task_curriculum import OpenSpeedTaskSampler,build_tasks


def test_stop_contract():
    x=torch.tensor([[.04,0,.09],[.04,0,.1],[.05,0,0],[.04,.04,0]])
    y=effective_stop_command(x)
    assert y[0].eq(0).all()
    torch.testing.assert_close(y[1:],x[1:])


@pytest.mark.parametrize("walking",[False,True])
def test_v16_config(walking):
    c=S10Stage1WalkV16EnvCfg() if walking else S10Stage1DriveV16EnvCfg()
    assert c.stage1_revision==16
    assert c.commands.base_velocity.capability["allocation"]==(.15,.35,.20,.20,.10)
    assert c.commands.base_velocity.support_profile["linear_speed_mps"]==(.02,.06)
    assert c.rewards.inactive_motion.weight==-.15
    assert c.sim.dt==S10Stage1DriveV15EnvCfg().sim.dt
    assert c.decimation==S10Stage1DriveV15EnvCfg().decimation


def test_opening_without_mastery():
    cfg=S10Stage1DriveV16EnvCfg().commands.base_velocity
    s=OpenSpeedTaskSampler(build_tasks(False),capability_cfg=cfg.capability,transition_cfg=cfg.transitions)
    i=next(i for i,t in enumerate(s.tasks) if t.group=="forward" and t.terrain==0 and bool(s.frontier[i]))
    g=s.group_ids[i]
    n=cfg.capability["minimum_episodes"]
    task=torch.full((n,),i,dtype=torch.long)
    ones=torch.ones(n)
    roles=torch.ones(n,dtype=torch.long)
    stages=torch.zeros(n,2,dtype=torch.long)
    for _ in range(cfg.capability["promotion_windows"]):
        s.update_separated_mastery(task,ones*.2,ones*.5,ones.bool(),ones,ones*.5,ones,stages,roles,ones*.8,ones*.8)
    assert s.speed_stage[g]==1
    assert s.unlocked_speed[g]==1
    assert s.mastered_speed[g]==-1
    saved=s.state_dict()
    s.load_state_dict(saved)
