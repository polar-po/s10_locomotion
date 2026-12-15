"""No physics or Isaac Lab needed."""
import numpy as np
import pytest

from s10_locomotion.research_cases import command_at, research_cases
from s10_locomotion.research_analysis import observed_cycles, statistics, valid_mask


@pytest.mark.parametrize("walking",[False,True])
def test_case_contract(walking):
    cases=research_cases(walking)
    assert {c["repeat"] for c in cases}=={0,1,2}
    assert {c["angle"] for c in cases}=={0,5,10,15,-5,-10,-15}
    assert {c["amplitude"] for c in cases}=={0,.005,.03}
    assert all(c["command"][1]==0 for c in cases) if not walking else True
    transition=next(c for c in cases if c["profile"]=="reverse")
    np.testing.assert_allclose(command_at(transition,4),transition["command"])
    np.testing.assert_allclose(command_at(transition,10),0)
    np.testing.assert_allclose(command_at(transition,14),-np.asarray(transition["command"]))
    np.testing.assert_allclose(command_at(transition,19),0)


def test_failure_censors_later_samples():
    a={"research_time":np.arange(6.),"done":np.array([[0],[0],[1],[0],[0],[0]])}
    assert valid_mask(a,{"duration_s":6},0).tolist()==[True,True,False,False,False,False]


def test_complete_contact_cycles_and_missing():
    t=np.arange(0,4,.1)
    contact=np.mod(np.arange(len(t)),10)<6
    all_valid=np.ones(len(t),bool)
    v=observed_cycles(contact,all_valid,t)
    assert v["frequency"]==pytest.approx(1.)
    assert v["duty"]==pytest.approx(.6)
    assert observed_cycles(np.ones(len(t),bool),all_valid,t)["frequency"] is None
    assert observed_cycles(contact,t<1.9,t)["duty"] is None


def test_error_metrics():
    s=statistics([1.,-1.,np.nan])
    assert s==dict(n=2,rmse=1.,mae=1.,bias=0.,p95=1.)
    assert statistics([])["rmse"] is None


def test_synthetic_research_summary_and_first_failure():
    from s10_locomotion.research_analysis import summarize_research
    n=10
    c=research_cases(False,1,"tracking")[0]
    c=dict(c,duration_s=10.)
    shape=(n,1)
    ground_xy=np.array([[.2,.2],[.2,-.2],[-.2,.2],[-.2,-.2]])
    foot=np.broadcast_to(np.c_[ground_xy,np.zeros(4)],(n,1,4,3)).copy()
    cmd=np.zeros((*shape,3));cmd[2:8,0,0]=.3
    velocity=cmd.copy();velocity[5:,:,0]=99
    done=np.zeros(shape,bool);done[5,0]=True
    arr=dict(research_time=np.arange(n,dtype=float),done=done,research_command=cmd,
             research_velocity=velocity,research_foot_world=foot,research_ground=np.zeros((*shape,4)),
             research_ground_valid=np.ones(shape),research_root_position=np.zeros((*shape,3)),
             research_wheel_speed=np.zeros((*shape,4)),research_joint_error=np.zeros((*shape,12)))
    r=summarize_research(dict(cases=[c],dt=1.),arr)[0]
    assert r["valid_samples"]==5
    assert not r["survived"]
    assert r["first_reset_s"]==6
    assert r["tracking"]["X_active"]["rmse"]==0
    assert r["estimator"]=={}
