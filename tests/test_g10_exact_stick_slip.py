"""Physical joint law for G10 (friction_mode exact_stick_slip): I q'' = Q - c q' - f, f = Td sign(q') sliding,
|f| <= Td stuck, solved EXACTLY per step under the ZOH input. No c dt / I stability limit (the explicit surrogate
diverges at c dt / I >= 2), exact stops, stiction under a held load. Plus the Coulomb rest-to-rest configuration."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from forceartgs_g9.physx_refinement import behavioral_fit as BF
from forceartgs_g9.physx_refinement import rest_to_rest_comparison as RC
from forceartgs_g9.physx_refinement.behavioral_contracts import (BehavioralContractError, load_wrench_config,
                                                                 wrench_to_fit_config)
from forceartgs_g9.physx_refinement.objective import Episode
from forceartgs_g9.physx_refinement.sapien_diagnostic import IsolatedSapienCpu, default_engine_python
from forceartgs_g9.physx_refinement.urdf_builder import write_single_joint_urdf

_spec = importlib.util.spec_from_file_location(
    "worker", Path(__file__).resolve().parents[1] / "forceartgs_g9/runtime_scripts/sapien_physx_worker.py")
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)
COUL = "configs/g9_real/rest_to_rest_compare_coulomb.yaml"


# ------------------------------------------------------------------------------------------- the step law (no engine)
def test_viscous_step_is_the_exact_exponential_at_any_c_dt_over_I():
    I, dt, Q = 0.5, 1e-3, 2.0
    for ratio in (0.01, 1.0, 2.0, 5.0, 500.0):
        c = ratio * I / dt
        v = W.exact_step(0.3, Q, I, c, 0.0, 0.0, dt)
        lam = c / I
        ref = 0.3 * math.exp(-lam * dt) + Q / c * (1 - math.exp(-lam * dt))
        assert v == pytest.approx(ref, rel=1e-12, abs=1e-15)
        assert abs(v) <= max(0.3, Q / c) + 1e-15                     # never overshoots: unconditionally stable


def test_coulomb_sticks_below_Td_breaks_above_and_stops_exactly():
    I, dt, Td = 0.5, 1e-3, 1.0
    assert W.exact_step(0.0, 0.99, I, 0.0, Td, Td, dt) == 0.0                  # held load below Td: no motion
    assert W.exact_step(0.0, -0.99, I, 3.0, Td, Td, dt) == 0.0
    assert W.exact_step(0.0, 1.5, I, 0.0, Td, Td, dt) == pytest.approx(0.5 * dt / I)   # (Q - Td) dt / I
    v = 1e-4                                                                    # slower than one step of braking
    assert W.exact_step(v, 0.0, I, 0.0, Td, Td, dt) == 0.0                     # stops inside the step, stays
    assert W.exact_step(v, 0.5, I, 2.0, Td, Td, dt) == 0.0                     # stops, |Q| < Td holds it
    v2 = W.exact_step(v, -1.5, I, 0.0, Td, Td, dt)                              # stops, then breaks the other way
    t0 = v / ((1.5 + Td) / I)
    assert v2 == pytest.approx(-(1.5 - Td) / I * (dt - t0), rel=1e-9)


def test_vectorized_over_candidates():
    v = W.exact_step(np.array([0.0, 0.2, -0.1]), 0.5, np.array([1.0, 2.0, 3.0]), np.array([0.0, 50.0, 5000.0]),
                     np.array([1.0, 0.1, 0.0]), np.array([1.0, 0.1, 0.0]), 1e-3)
    assert v.shape == (3,) and v[0] == 0.0 and np.all(np.isfinite(v))


# ------------------------------------------------------------------------------------------- actual PhysX
HAVE = importlib.util.find_spec("sapien") is not None or default_engine_python() is not None
engine = pytest.mark.skipif(not HAVE, reason="no SAPIEN interpreter")


@pytest.fixture(scope="module")
def urdf(tmp_path_factory):
    d = tmp_path_factory.mktemp("exact")
    return write_single_joint_urdf(d / "j.urdf", joint_type="revolute", axis=[0, 0, 1.0], origin=np.zeros(3), mass=2.0,
                                   com_ref=np.array([0.4, 0.0, 0.0]), inertia_com_ref=np.diag([0.02, 0.03, 0.04]),
                                   q_ref=0.0)


def _ep(levels, tf, T=1.2):
    t = np.arange(0, T + 1e-9, 0.01)
    return Episode("x", t, np.zeros_like(t), np.full(len(t), 1e-3), 0.0, 0.0, np.asarray(tf, float),
                   np.asarray(levels, float), "forced", exploratory_assumptions_accepted=True)


def _P(c, Td):
    return BF.params_from(dict(rho_scale=1.0, armature=0.0, dynamic_effort=Td, static_excess=0.0, viscous=c))


@engine
def test_engine_heavy_damping_matches_closed_form_where_the_surrogate_diverges(urdf):
    I, dt = urdf["axis_inertia"], 1e-3
    kw = dict(moving_link="moving_link", joint_name="joint", dt=dt, gravity=[0, 0, 0])
    ex = IsolatedSapienCpu(urdf["path"], friction_mode="exact_stick_slip", **kw)
    sur = IsolatedSapienCpu(urdf["path"], friction_mode="external_effort_surrogate", **kw)
    try:
        c = 5.0 * I / dt                                                       # c dt / I = 5
        r = ex(_P(c, 0.0), _ep([1.0, 0.0], [0.0, 0.5]))
        lam, t = c / I, np.arange(0, 1.2 + 1e-9, 0.01)
        t1 = np.minimum(t, 0.5)
        q1 = (t1 - (1 - np.exp(-lam * t1)) / lam) / c
        v1 = (1 - np.exp(-lam * t1)) / c
        qa = q1 + v1 * (1 - np.exp(-lam * np.maximum(t - 0.5, 0))) / lam
        assert np.max(np.abs(np.asarray(r.q) - qa)) < 2e-3 * np.max(qa)
        assert r.diagnostics["readback"]["engine_measured_inertia"] == pytest.approx(I, rel=1e-3)
        bad = np.asarray(sur(_P(c, 0.0), _ep([1.0, 0.0], [0.0, 0.5])).q)
        assert not np.all(np.isfinite(bad)) or np.max(np.abs(bad)) > 100 * np.max(qa)   # explicit: diverges
    finally:
        ex.close()
        sur.close()


@engine
def test_engine_stiction_holds_a_load_below_Td_and_parks_after_the_push(urdf):
    ex = IsolatedSapienCpu(urdf["path"], friction_mode="exact_stick_slip", moving_link="moving_link",
                           joint_name="joint", dt=1e-3, gravity=[0, 0, 0])
    try:
        q = np.asarray(ex(_P(0.0, 1.0), _ep([0.6, 0.0], [0.0, 0.3])).q)
        assert np.max(np.abs(q)) == 0.0                                        # never breaks away
        t = np.arange(0, 1.2 + 1e-9, 0.01)
        q = np.asarray(ex(_P(5.0, 1.0), _ep([2.0, 0.8], [0.0, 0.3])).q)        # push, then HOLD 0.8 < Td
        assert np.ptp(q[t > 0.8]) == 0.0 and q[-1] > 0.01                      # moved, then parked under the load
    finally:
        ex.close()


# ------------------------------------------------------------------------------------------- Coulomb configuration
def test_coulomb_rest_to_rest_config_fits_Td_with_the_exact_law():
    cfg = RC.load_r2r_config(COUL)
    assert cfg["model"]["terms"] == ["inertia", "viscous", "coulomb"] and cfg["model"]["coulomb"] is True
    w = load_wrench_config(cfg["physx"]["use_existing_simplified_config"])
    assert w["physics"]["friction_mode"] == "exact_stick_slip" and w["physics"]["coulomb_friction"] == "fitted"
    b = BF.bounds_for(wrench_to_fit_config(w)["model"], 0.5, 2.0)
    assert b["dynamic_effort"][1] > 0 and b["viscous"][1] > 0
    assert "coulomb" in RC.model_label(cfg).lower()
    two = RC.load_r2r_config("configs/g9_real/rest_to_rest_compare.yaml")
    assert two["model"]["terms"] == ["inertia", "viscous"] and "Coulomb off" in RC.model_label(two)


def test_exact_law_refuses_gravity():
    with pytest.raises(BehavioralContractError, match="gravity zero"):
        load_wrench_config({"physics": {"friction_mode": "exact_stick_slip", "gravity": "geometry"}})


def test_rest_load_gives_the_stiction_warm_start():
    b = dict(dynamic_effort=(0.0, 50.0), rho_scale=(0.1, 10.0), viscous=(0.0, 100.0), armature=(0.0, 0.0),
             static_excess=(0.0, 0.0))
    ep = type("E", (), {})()
    ep.endpoint_evidence = dict(stationary_load=dict(
        initial=dict(status="NO_SIGNIFICANT_STATIONARY_LOAD", mean_Q=0.01, se=0.01),
        terminal=dict(status="UNMODELED_STATIONARY_LOAD", mean_Q=-3.2, se=0.1)))
    rl = RC.rest_load_start(ep, b)
    assert rl["Td_start"] == pytest.approx(3.2)
    st = RC.coulomb_starts({"a": BF.params_from(dict(rho_scale=1.0, armature=0.0, dynamic_effort=0.0,
                                                     static_excess=0.0, viscous=1.0))}, rl["Td_start"], b)
    assert set(st) == {"a", "a+coulomb_rest_load"} and st["a+coulomb_rest_load"].dynamic_effort == pytest.approx(3.2)
    ep.endpoint_evidence["stationary_load"]["terminal"]["status"] = "NO_SIGNIFICANT_STATIONARY_LOAD"
    assert RC.rest_load_start(ep, b)["Td_start"] == 0.0
