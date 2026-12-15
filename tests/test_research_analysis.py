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
