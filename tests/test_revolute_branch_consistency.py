"""Revolute q(t) branch consistency (spec FORCEARTGS_CODEX_DEFINITIVE_REVOLUTE_2PI_BRANCH_FIX.md, T01-T34).

A revolute pose is periodic (R(q) = R(q + 2 pi k)); finite differences of raw q are not. These tests check that the
optimiser's objective (vision + temporal prior + Stage-E rows), its in-solver missing-frame interpolation, the EM loop,
the covariance, the exported q, the JointAuthority, the frozen-joint extension and the rate consumers all see ONE
continuous angle -- and that prismatic behaviour is bit-for-bit unchanged.

T25/T26 re-fit cached discovery runs of ANY scene (real or simulated) listed in ``FORCEARTGS_BRANCH_CHECK_RUNS``
(``os.pathsep``-separated discovery ``fit`` dirs holding ``tracks_observations.npz``, ``manifest.json`` and
``joint_candidates.json``; the scene root is read from the manifest, or given as ``<fit dir>=<scene root>``); without
it they are skipped with the missing input named.
"""
import dataclasses
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))
sys.path.insert(0, str(ROOT / "tests"))
from estimotion_2part.joint_discovery import angle_branch as ab  # noqa: E402
from estimotion_2part.joint_discovery import geometry_fit as GF  # noqa: E402
from estimotion_2part.joint_discovery import torch_lsq  # noqa: E402
from estimotion_2part.joint_discovery.candidates import Seed  # noqa: E402
from estimotion_2part.joint_discovery.config import JointDiscoveryConfig  # noqa: E402
from estimotion_2part.joint_discovery.frozen_joint_extension import _final_lift, extend_authority  # noqa: E402
from estimotion_2part.joint_discovery.integration_contract import (AuthorityError, CameraEntry,  # noqa: E402
                                                                   JointAuthority, _revolute_branch_for_authority,
                                                                   require_dynamics_ready)
from estimotion_2part.joint_discovery.observations import FrameMap, TrackObservations  # noqa: E402
from estimotion_2part.joint_discovery.rigid_kinematics import A_joint, apply_joint  # noqa: E402
from estimotion_2part.joint_discovery.synthetic import make_scene  # noqa: E402
from estimotion_2part.joint_discovery.tcp_contact import joint_rate  # noqa: E402

TP = 2 * np.pi
FRIDGE = np.array([1.298, 7.563, 1.262, 1.241, 1.225, 0.0, -0.5])
WASHER = np.array([-0.618, -0.611, -6.886, -0.594, -0.588, 0.0, 0.04])


def _ts(n, fps=30.0):
    return np.arange(n) / fps


# =========================================================================== T01-T08 pure angular representation
def test_t01_fridge_spike_repaired_without_changing_any_pose():
    L = ab.revolute_lift(FRIDGE, np.ones(7, bool), _ts(7), 5)
    assert L.status == "CONTINUOUS"
    np.testing.assert_allclose(L.q, [1.298, 7.563 - TP, 1.262, 1.241, 1.225, 0.0, -0.5], atol=1e-12)
    assert L.diagnostics["turns_nonzero"] == {1: -1}
    assert np.max(np.abs(ab.circular_delta(L.q, FRIDGE))) < 1e-12            # every pose unchanged
    assert L.diagnostics["max_abs_lifted_step_rad"] < 1.3 and L.diagnostics["max_abs_raw_step_rad"] > 6


def test_t02_washer_negative_spike_repaired_identically():
    L = ab.revolute_lift(WASHER, np.ones(7, bool), _ts(7), 5)
    assert L.status == "CONTINUOUS" and L.diagnostics["turns_nonzero"] == {2: 1}
    np.testing.assert_allclose(L.q[2], -6.886 + TP, atol=1e-12)
    assert np.max(np.abs(ab.circular_delta(L.q, WASHER))) < 1e-12


def _smooth_traj(n=60, amp=2.5, seed=0):
    t = _ts(n)
    return t, amp * np.sin(2 * np.pi * 0.4 * t) + 0.6 * t


def test_t03_reference_in_the_middle_keeps_gauge_and_angles_on_both_sides():
    t, q = _smooth_traj()
    ref = 31
    q = q - q[ref]
    bad = q.copy()
    bad[[5, 50]] += [TP, -TP]
    L = ab.revolute_lift(bad, np.ones(len(q), bool), t, ref)
    assert L.q[ref] == 0.0
    np.testing.assert_allclose(L.q, q, atol=1e-12)


def test_t04_multiple_isolated_and_consecutive_turn_errors():
    t, q = _smooth_traj(seed=1)
    q = q - q[0]
    bad = q.copy()
    bad[[3, 4]] += TP                      # two consecutive corrupted frames
    bad[10] -= 2 * TP
    bad[22] += 3 * TP
    bad[40] -= TP
    L = ab.revolute_lift(bad, np.ones(len(q), bool), t, 0)
    np.testing.assert_allclose(L.q, q, atol=1e-11)
    assert L.diagnostics["n_corrected"] == 5


def test_t05_independent_offsets_at_every_other_sample():
    rng = np.random.default_rng(5)
    t, q = _smooth_traj(n=80)
    q = q - q[0]
    k = np.zeros(len(q), int)
    k[1::2] = rng.integers(-4, 5, len(k[1::2]))
    L = ab.revolute_lift(q + TP * k, np.ones(len(q), bool), t, 0)
    np.testing.assert_allclose(L.q, q, atol=1e-10)
    assert np.max(np.abs(ab.circular_delta(L.q, q + TP * k))) < 1e-10


def test_t06_genuine_multi_turn_sweep_is_preserved():
    t = _ts(200)
    q = 3.5 * TP * (t / t[-1]) ** 1.5                                       # 3.5 turns, accelerating
    L = ab.revolute_lift(ab.wrap_pi(q), np.ones(200, bool), t, 0)
    assert L.status == "CONTINUOUS"
    np.testing.assert_allclose(L.q, q, atol=1e-10)
    assert L.q[-1] > 3 * TP                                                 # never clipped to (-pi, pi]


def test_t07_bad_inputs_fail_clearly_and_missing_ends_are_extrapolated():
    t, q = _smooth_traj(n=20)
    q = q - q[5]
    with pytest.raises(ab.BranchInputError, match="non-finite q"):
        ab.revolute_lift(np.where(np.arange(20) == 3, np.nan, q), np.ones(20, bool), t, 5)
    with pytest.raises(ab.BranchInputError, match="strictly increasing"):
        ab.revolute_lift(q, np.ones(20, bool), np.r_[t[:10], t[9], t[11:]], 5)
    with pytest.raises(ab.BranchInputError, match="strictly increasing"):
        ab.revolute_lift(q, np.ones(20, bool), t[::-1], 5)
    obs = np.ones(20, bool)
    obs[[0, 1, 18, 19, 8, 9]] = False                                       # missing first/last + a masked gap
    bad = np.where(obs, q, np.nan)
    bad[12] += TP
    qf, L, fk = ab.lift_and_interpolate(bad, obs, t, 5)
    assert list(fk[[0, 1, 18, 19]]) == ["extrapolated"] * 4 and list(fk[[8, 9]]) == ["interpolated"] * 2
    np.testing.assert_allclose(qf[obs], q[obs], atol=1e-12)
    assert qf[0] == qf[2] and qf[19] == qf[17]                              # held, never invented motion
    np.testing.assert_allclose(qf[8], q[7] + (q[10] - q[7]) / 3, atol=1e-12)  # shortest arc, time fraction


def test_t08_long_gap_reports_ambiguous_winding_instead_of_inventing_turns():
    t = _ts(40)
    q = 1.5 * t                                                              # 1.5 rad/s
    obs = np.ones(40, bool)
    obs[10:30] = False                                                       # 0.67 s gap
    t2 = t.copy()
    t2[30:] += 8.0                                                           # ... and an 8 s hole in the timeline
    L = ab.revolute_lift(ab.wrap_pi(q), obs, t2, 0)
    assert L.status == "AMBIGUOUS_WINDING"
    gaps = L.diagnostics["ambiguous_gaps"]
    assert len(gaps) == 1 and gaps[0]["index_a"] == 9 and gaps[0]["index_b"] == 30
    # the working lift takes the minimum-motion arc and says so; it does not claim the true number of turns
    assert abs(L.q[30] - L.q[9]) <= np.pi


# =========================================================================== solver fixtures
def _fit_problem(kind="revolute", seed=0, T=16, drop=(4, 5, 11), max_angle_deg=60.0):
    sc = make_scene(kind, seed=seed, T=T, max_angle_deg=max_angle_deg)
    for t in drop:                                                           # frames without any visual row
        sc.obs.uv_valid[sc.obs.time == t] = False
    cfg = JointDiscoveryConfig(mode="calibrated_joint_aware").validate()
    P = GF.Problem(sc.obs, sc.calibs, cfg, ref=0, use_depth=True)
    return sc, cfg, P


def _run_fit(kind, sc, P, q0, nfev=40, extra=None, spy=None):
    a, o = sc.gt_axis, sc.gt_origin
    X = GF.initial_moving_anchors(P, kind, a, o, q0)
    fit_tracks = np.flatnonzero(sc.gt_moving & P.eligible)
    w = sc.gt_moving.astype(float)
    seen = {}
    real = torch_lsq.solve

    def capture(rows, X0, loss, f_scale, max_nfev, extra=None, **kw):
        first = "rows" not in seen
        res = real(rows, X0, loss, f_scale, max_nfev, extra=extra, **kw)
        if first:                                  # the main solve (later calls: re-linearisation / re-solve)
            seen.update(rows=rows, X0=X0, loss=loss, f_scale=f_scale, extra=extra, res=res)
            if spy is not None:
                res = spy(res, rows)
        return res
    torch_lsq.solve = capture
    try:
        out = GF.fit_geometry(kind, a, o, q0, X, fit_tracks, w, P, max_nfev=nfev, extra=extra)
    finally:
        torch_lsq.solve = real
    return out, seen


@pytest.fixture(scope="module")
def rev():
    sc, cfg, P = _fit_problem()
    q0 = sc.gt_q - sc.gt_q[0]
    out, seen = _run_fit("revolute", sc, P, q0)
    return sc, cfg, P, q0, out, seen


# =========================================================================== T09-T18 optimiser / regulariser
def test_t09_objective_and_every_prior_residual_invariant_to_turns_at_observed_frames(rev):
    sc, cfg, P, q0, out, seen = rev
    rows, res = seen["rows"], seen["res"]
    assert rows.interp is not None and len(rows.interp["miss"]) == 3        # the dropped frames are interpolated
    base = torch_lsq.objective_terms(rows, res.x, cfg.fit.robust_loss, cfg.fit.robust_f_scale)
    rng = np.random.default_rng(9)
    nj, nq = 4, len(rows.free_q)
    for _ in range(5):
        x = res.x.copy()
        x[nj:nj + nq] += TP * rng.integers(-3, 4, nq)
        ev = torch_lsq.objective_terms(rows, x, cfg.fit.robust_loss, cfg.fit.robust_f_scale)
        for k in ("cost", "cost_vision", "cost_prior"):
            assert abs(ev[k] - base[k]) <= 1e-9 * max(1.0, base[k]), k
        np.testing.assert_allclose(ev["prior_residuals"], base["prior_residuals"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(ab.wrap_pi(ev["q_full"] - base["q_full"]), 0, atol=1e-9)


def test_t10_spike_gives_a_huge_euclidean_acceleration_and_none_with_the_fix():
    ts = _ts(7)
    old = ab.temporal_prior_residuals(FRIDGE, ts, 50.0, kind="prismatic")   # the pre-fix (Euclidean) prior
    new = ab.temporal_prior_residuals(FRIDGE, ts, 50.0, kind="revolute")
    clean = FRIDGE.copy()
    clean[1] -= TP
    assert np.max(np.abs(old)) > 200 and np.max(np.abs(old)) > 10 * np.max(np.abs(new))  # 2 pi / dt^2 / sigma
    np.testing.assert_allclose(new, ab.temporal_prior_residuals(clean, ts, 50.0, kind="prismatic"), atol=1e-9)
    w = ab.temporal_prior_residuals(WASHER, ts, 50.0, kind="revolute")
    wc = WASHER.copy()
    wc[2] += TP
    np.testing.assert_allclose(w, ab.temporal_prior_residuals(wc, ts, 50.0, kind="prismatic"), atol=1e-9)
    # the same camera pose: vision sees identical points for the spiked and the clean sample
    X = np.array([[0.4, 0.1, 0.2]])
    for spk, cl in ((FRIDGE[1], clean[1]), (WASHER[2], wc[2])):
        a = apply_joint("revolute", np.array([0, 0, 1.0]), np.zeros(3), np.array([spk]), X)
        b = apply_joint("revolute", np.array([0, 0, 1.0]), np.zeros(3), np.array([cl]), X)
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-12)


def _bare_problem(ts, free, interp, sigma=50.0):
    T = len(ts)
    z = np.zeros((0,))
    v = torch_lsq.VisionRows(kind="revolute", axis0=np.array([0, 0, 1.0]), e1=np.array([1.0, 0, 0]),
                             e2=np.array([0, 1.0, 0]), origin0=np.zeros(3), q0=np.zeros(T), free_q=free,
                             k=z.astype(int), t=z.astype(int), R_cw=np.zeros((0, 3, 3)), t_cw=np.zeros((0, 3)),
                             Kc=np.zeros((0, 3, 3)), uv_obs=np.zeros((0, 2)), z_obs=z, dz=z.astype(bool), sz=z, sw=z,
                             uv_scale=None, sigma_px=1.0, timestamps=ts, prior_sigma=sigma, interp=interp)
    return torch_lsq._Problem(v, 0, torch.device("cpu")), v


def test_t11_irregular_timestamps_exact_normalisation_and_jacobian():
    rng = np.random.default_rng(11)
    ts = np.cumsum(rng.uniform(0.02, 0.07, 14))
    obs = np.ones(14, bool)
    obs[[3, 4, 9]] = False
    plan = ab.interpolation_plan(obs, ts)
    free = np.flatnonzero(obs)[1:]
    P, _ = _bare_problem(ts, free, plan)
    q_true = 0.9 * np.sin(3 * ts)
    q_true -= q_true[0]
    qf = torch.tensor(q_true[free] + TP * rng.integers(-2, 3, len(free)), dtype=torch.float64)
    r = P.prior_rows(qf).numpy()
    full = np.zeros(14)
    full[free] = qf.numpy()
    q_np = ab.apply_plan(full, plan)
    np.testing.assert_allclose(r, ab.temporal_prior_residuals(q_np, ts, 50.0), atol=1e-9)
    J = torch.func.jacfwd(P.prior_rows)(qf).numpy()
    h = 1e-6
    Jfd = np.stack([(P.prior_rows(qf + h * torch.eye(len(qf), dtype=torch.float64)[c]).numpy()
                     - P.prior_rows(qf - h * torch.eye(len(qf), dtype=torch.float64)[c]).numpy()) / (2 * h)
                    for c in range(len(qf))], 1)
    np.testing.assert_allclose(J, Jfd, rtol=1e-6, atol=1e-4)
    assert np.abs(J[:, list(free).index(5)]).sum() > 0                       # the missing frame 4 depends on q_5
    if torch.cuda.is_available():
        v = dataclasses.replace(_bare_problem(ts, free, plan)[1])
        Pc = torch_lsq._Problem(v, 0, torch.device("cuda"))
        Jc = torch.func.jacfwd(Pc.prior_rows)(qf.cuda()).cpu().numpy()
        np.testing.assert_allclose(Jc, J, atol=1e-9)


def test_t12_missing_frames_follow_the_optimised_neighbours_inside_the_solver():
    ts = _ts(10)
    obs = np.ones(10, bool)
    obs[[4, 5]] = False
    plan = ab.interpolation_plan(obs, ts)
    free = np.flatnonzero(obs)[1:]
    P, v = _bare_problem(ts, free, plan)
    qf = torch.linspace(0.1, 1.0, len(free), dtype=torch.float64)
    q1 = P.q_full(qf).numpy()
    qf2 = qf.clone()
    qf2[list(free).index(6)] += 0.3
    q2 = P.q_full(qf2).numpy()
    assert q2[4] != q1[4] and q2[5] != q1[5]                                 # not frozen seeds any more
    np.testing.assert_allclose(q2[5], q2[3] + (2 / 3) * (q2[6] - q2[3]), atol=1e-12)
    Pold = torch_lsq._Problem(dataclasses.replace(v, interp=None), 0, torch.device("cpu"))
    assert Pold.q_full(qf)[4] == Pold.q_full(qf2)[4]                         # the old behaviour (seed frozen)


def test_t13_solver_cost_equals_recomputed_objective_for_original_shifted_and_exported_states(rev):
    sc, cfg, P, q0, out, seen = rev
    rows, res = seen["rows"], seen["res"]
    ev = torch_lsq.objective_terms(rows, res.x, cfg.fit.robust_loss, cfg.fit.robust_f_scale)
    assert abs(ev["cost"] - res.cost) <= 1e-9 * max(1, res.cost)
    x = res.x.copy()
    x[4:4 + len(rows.free_q)] += TP
    ev2 = torch_lsq.objective_terms(rows, x, cfg.fit.robust_loss, cfg.fit.robust_f_scale)
    assert abs(ev2["cost"] - res.cost) <= 1e-9 * max(1, res.cost)
    info = out[-1]
    par = info["revolute_branch"]["objective_parity"]
    assert info["revolute_branch"]["status"] == "ACCEPTED"
    assert par["abs_cost_difference"] <= par["tolerance"] and par["pose_parity_max_rad"] <= 1e-9
    q_exp = out[2]
    np.testing.assert_allclose(ab.wrap_pi(q_exp - ev["q_full"]), 0, atol=1e-9)   # exported = solver SO(2) trajectory


def test_t14_injected_branch_error_in_the_initialiser_gives_the_same_fit():
    sc, cfg, P = _fit_problem(seed=2)
    q0 = sc.gt_q - sc.gt_q[0]
    clean, _ = _run_fit("revolute", sc, P, q0)
    bad = q0.copy()
    bad[7] += TP
    bad[12] -= TP
    spk, _ = _run_fit("revolute", sc, P, bad)
    np.testing.assert_allclose(spk[0], clean[0], atol=1e-9)                  # axis
    np.testing.assert_allclose(spk[1], clean[1], atol=1e-9)                  # hinge
    np.testing.assert_allclose(spk[2], clean[2], atol=1e-9)                  # q
    assert abs(spk[-1]["cost"] - clean[-1]["cost"]) <= 1e-8 * max(1, clean[-1]["cost"])
    assert spk[-1]["revolute_branch"]["seed"]["n_corrected"] == 2


def test_t15_em_seed_and_iterations_never_reintroduce_a_spike():
    sc, cfg, P = _fit_problem(seed=3, T=14, drop=(6,))
    q0 = sc.gt_q - sc.gt_q[0]
    bad = q0.copy()
    bad[[4, 9]] += [TP, -2 * TP]
    c_bad, nll_bad = GF.fit_hypothesis(P, Seed("revolute", sc.gt_axis, sc.gt_origin, bad, np.ones(14, bool), {}),
                                       em_iterations=3)
    c_ok, nll_ok = GF.fit_hypothesis(P, Seed("revolute", sc.gt_axis, sc.gt_origin, q0, np.ones(14, bool), {}),
                                     em_iterations=3)
    rb = c_bad.diagnostics["revolute_branch"]
    assert rb["em"]["seed"]["n_corrected"] == 2 and not rb["em"]["winding_changed_between_iterations"]
    assert np.max(np.abs(np.diff(c_bad.q))) < 0.5
    np.testing.assert_allclose(c_bad.q, c_ok.q, atol=1e-8)
    assert abs(nll_bad - nll_ok) <= 1e-6 * max(1, abs(nll_ok))


def test_t16_covariance_from_the_accepted_state_and_stable_under_a_turn(rev):
    sc, cfg, P, q0, out, seen = rev
    q_unc = out[4]
    obs_t = out[5]
    assert np.isfinite(q_unc[obs_t]).all() and np.isnan(q_unc[~obs_t]).all()   # missing frames: no measured sigma
    # force the solver to land on another branch at two frames: the fit must lift, verify and RECOMPUTE the blocks
    sc2, cfg2, P2 = _fit_problem()
    out2, seen2 = _run_fit("revolute", sc2, P2, sc2.gt_q - sc2.gt_q[0], spy=_branch_jump)
    rb = out2[-1]["revolute_branch"]
    assert rb["covariance"]["recomputed"] and rb["n_solver_samples_corrected"] == 2
    assert rb["covariance"]["relative"] < 1e-8
    np.testing.assert_allclose(out2[4], q_unc, rtol=1e-6, equal_nan=True)
    np.testing.assert_allclose(out2[2], out[2], atol=1e-9)


def _branch_jump(res, rows):
    """Simulate the optimiser ending on another 2 pi branch at two observed frames (same poses): x shifted, and the
    complete trajectory the objective sees recomputed from it (in-solver interpolation included)."""
    x = res.x.copy()
    x[4 + 2] += TP
    x[4 + 6] -= TP
    q = torch_lsq.objective_terms(rows, x, "linear", 1.0)["q_full"]
    return torch_lsq.TorchLSQResult(**{**res.__dict__, "x": x, "q_full": q})


PRE_FIX_COMMIT = "3f93fec"            # last commit before the branch fix (the baseline stays valid after committing)


def _load_head_package(tmp):
    """The joint_discovery package with geometry_fit.py / torch_lsq.py as committed at PRE_FIX_COMMIT."""
    src = ROOT / "estimotion_2part" / "joint_discovery"
    dst = Path(tmp) / "jd_head_pkg" / "jd_head"
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    (dst.parent / "__init__.py").write_text("")
    for name in ("geometry_fit.py", "torch_lsq.py"):
        txt = subprocess.run(["git", "-C", str(ROOT), "show", f"{PRE_FIX_COMMIT}:estimotion_2part/joint_discovery/{name}"],
                             capture_output=True, text=True, check=True).stdout
        (dst / name).write_text(txt)
    sys.path.insert(0, str(dst.parent))
    return importlib.import_module("jd_head.geometry_fit"), importlib.import_module("jd_head.torch_lsq")


def test_t17_prismatic_fit_is_bit_for_bit_the_pre_fix_result(tmp_path):
    try:
        GF_old, _ = _load_head_package(tmp_path)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        pytest.skip(f"git commit {PRE_FIX_COMMIT} not available: {e}")
    sc = make_scene("prismatic", seed=4, T=14)
    sc.obs.uv_valid[sc.obs.time == 5] = False
    cfg = JointDiscoveryConfig(mode="calibrated_joint_aware").validate()
    outs = []
    for G in (GF, GF_old):
        P = G.Problem(sc.obs, sc.calibs, cfg, ref=0, use_depth=True)
        q0 = sc.gt_q - sc.gt_q[0]
        X = G.initial_moving_anchors(P, "prismatic", sc.gt_axis, None, q0)
        fit = np.flatnonzero(sc.gt_moving & P.eligible)
        outs.append(G.fit_geometry("prismatic", sc.gt_axis, None, q0, X, fit, sc.gt_moving.astype(float), P,
                                   max_nfev=30))
    new, old = outs
    for i in (0, 2, 3, 4, 5):
        np.testing.assert_array_equal(np.asarray(new[i], float), np.asarray(old[i], float))
    assert new[6]["cost"] == old[6]["cost"] and "revolute_branch" not in new[6]


def test_t18_stage_e_rows_are_periodic_in_q_and_rates_are_branch_free():
    from estimotion_2part.joint_discovery.physical_selection import PhysicalConfig, PhysicalResiduals
    from estimotion_2part.joint_discovery.wrench_physics import ForceDirectionRows
    T = 12
    ts = _ts(T, 10)
    q = 0.4 * np.sin(ts * 2)
    q -= q[0]
    rng = np.random.default_rng(18)
    p = np.c_[0.4 + 0.01 * np.arange(T), np.full(T, 0.1), np.full(T, 0.2)]
    f = rng.normal(size=(T, 3))
    u, o = np.array([0, 0, 1.0]), np.array([0.0, 0, 0])
    q_bad = q + TP * rng.integers(-2, 3, T)
    fr = ForceDirectionRows(f, p, ts, np.arange(2, 10), 20.0)
    np.testing.assert_allclose(fr.residuals("revolute", u, o, q_bad), fr.residuals("revolute", u, o, q), atol=1e-9)
    pr = PhysicalResiduals(p, ts, np.arange(1, 10), (np.zeros(3), np.array([1.0, 0, 0])), PhysicalConfig(),
                           force=f, force_t=np.arange(2, 9), mu=0.3)
    np.testing.assert_allclose(pr.residuals("revolute", u, o, q_bad), pr.residuals("revolute", u, o, q), atol=1e-9)
    np.testing.assert_allclose(joint_rate(q_bad, ts, "revolute"), joint_rate(q, ts), atol=1e-9)
    assert np.nanmax(np.abs(joint_rate(q_bad, ts) - joint_rate(q, ts))) > 10    # the Euclidean rate is corrupted


# =========================================================================== T19-T24 authority and downstream
def _ext_scene(q_rel, T=80, clip=(25, 50), noise=0.0015, seed=7, drift_m=0.0, drift_deg=0.0, prof=None):
    rng = np.random.default_rng(seed)
    u, o = np.array([0.0, 0.0, 1.0]), np.array([0.3, 0.0, 0.0])
    ref = clip[0]
    qa = q_rel - q_rel[ref]
    Xc = o + np.c_[rng.uniform(0.25, 0.6, 70), rng.uniform(-0.1, 0.1, 70), rng.uniform(-0.3, 0.3, 70)]
    Xs = rng.uniform(-0.4, 0.4, (150, 3)) + np.array([0.2, 0.6, 0.0])     # the base (static part of the object)
    prof = np.zeros(T) if prof is None else prof
    ctr = np.array([0.2, 0.4, 0.0])                                      # nudge centre (as the base-frame fixture)
    Rz = lambda th: np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])  # noqa: E731
    D = [(Rz(np.radians(drift_deg) * (p - prof[ref])), np.array([drift_m * (p - prof[ref]), 0, 0])) for p in prof]
    A = np.asarray(A_joint("revolute", u, o, qa), float)
    trk, tim, xw = [], [], []
    for i, X in enumerate(Xc):
        for t in range(T):
            trk.append(i)
            tim.append(t)
            x = A[t, :3, :3] @ X + A[t, :3, 3]
            xw.append((x - ctr) @ D[t][0].T + ctr + D[t][1] + rng.standard_normal(3) * noise)
    for j, X in enumerate(Xs):
        for t in range(T):
            trk.append(70 + j)
            tim.append(t)
            xw.append((X - ctr) @ D[t][0].T + ctr + D[t][1] + rng.standard_normal(3) * noise)
    M, N = len(trk), 70 + len(Xs)
    rgbd = np.arange(T)
    fm = FrameMap(rgbd, 2 * rgbd, 2 * rgbd / 50.0, provenance="synthetic")
    obs = TrackObservations(["cam_001"], fm, cam=np.zeros(M, int), track=np.array(trk), time=np.array(tim),
                            uv=np.zeros((M, 2)), uv_conf=np.ones(M), uv_valid=np.ones(M, bool), z=np.ones(M),
                            depth_valid=np.ones(M, bool), depth_edge=np.zeros(M, bool), mask_valid=np.ones(M, bool),
                            x_w=np.asarray(xw), track_camera=np.zeros(N, int), track_local_id=np.arange(N),
                            track_query_time=np.zeros(N, int))
    q_world = qa + np.radians(drift_deg) * (prof - prof[ref])
    a, b = clip
    cams = {"cam_001": CameraEntry("cam_001", np.eye(3), np.eye(4), 640, 480, "synthetic")}
    auth = JointAuthority(joint_type="revolute", axis_world=u, origin_world=o, q=q_world[a:b + 1].copy(),
                          q_valid=np.ones(b - a + 1, bool), reference_time_index=0, rgbd_frame_index=rgbd[a:b + 1],
                          source_frame_index=2 * rgbd[a:b + 1], timestamp_s=2 * rgbd[a:b + 1] / 50.0, cameras=cams,
                          q_sigma=np.full(b - a + 1, 0.003))
    auth.validate()
    return auth, obs, qa


def _smooth(T, a=20, b=60):
    s = np.clip((np.arange(T) - a) / float(b - a), 0, 1)
    return 3 * s ** 2 - 2 * s ** 3


def test_t19_extension_with_per_frame_angles_on_other_branches_matches_the_parent():
    prof = _smooth(80)
    q_rel = -2.0 + 5.8 * prof                                              # the parent clip spans > pi
    auth, obs, qa = _ext_scene(q_rel)
    assert np.ptp(auth.q) > np.pi
    r = extend_authority(auth, obs, base_frame=False)
    assert r["status"] == "EXTENDED", r["report"].get("reason")
    v = r["report"]["validation"]
    assert v["branch_alignment"]["status"] == "CONTINUOUS" and v["branch_alignment"]["n_turns_applied"] > 0
    assert v["rms_difference"] <= v["tolerance"] and not v["branch_mismatch_frames"]
    new = r["authority"]
    assert np.max(np.abs(new.q - qa)) < 0.01                               # one continuous angle, > pi of travel
    np.testing.assert_array_equal(new.q[25:51], auth.q)                    # parent samples untouched
    rb = new.derived_from["revolute_branch"]
    assert rb["winding_certified"] and rb["winding"] == "CONTINUOUS"
    assert require_dynamics_ready(new) == "CONTINUOUS"


def test_t20_base_frame_extension_lifts_the_relative_coordinate_with_the_joint_frozen():
    prof = _smooth(80)
    q_rel = -2.0 + 5.8 * prof
    auth, obs, qa = _ext_scene(q_rel, drift_m=0.008, drift_deg=1.5, prof=prof)
    r = extend_authority(auth, obs)
    assert r["status"] == "EXTENDED", r["report"].get("reason")
    assert r["report"]["base_frame"]["applied"], r["report"]["base_frame"].get("reason")
    new = r["authority"]
    assert np.max(np.abs(new.q - qa)) < 0.01                               # relative-to-base, continuous
    np.testing.assert_array_equal(new.axis_world, auth.axis_world)
    np.testing.assert_array_equal(new.origin_world, auth.origin_world)
    assert new.derived_from["q_frame"].startswith("BASE")


def test_t21_long_gap_in_an_extension_is_reported_and_withheld_from_dynamics():
    ts = np.r_[_ts(20), 30.0 + _ts(20)]                                     # a 29 s hole
    q = 1.2 * np.r_[_ts(20), 30.0 + _ts(20)]
    is_parent = np.r_[np.ones(20, bool), np.zeros(20, bool)]
    out, rb = _final_lift(ab.wrap_pi(q), ts, 0, is_parent, None)
    assert rb["winding"] == "AMBIGUOUS_WINDING" and not rb["winding_certified"] and rb["ambiguous_gaps"]
    cams = {"cam_001": CameraEntry("cam_001", np.eye(3), np.eye(4), 640, 480, "synthetic")}
    a = JointAuthority(joint_type="revolute", axis_world=np.array([0, 0, 1.0]), origin_world=np.zeros(3), q=out,
                       q_valid=np.ones(40, bool), reference_time_index=0, rgbd_frame_index=np.arange(40),
                       source_frame_index=np.arange(40), timestamp_s=ts, cameras=cams,
                       derived_from=dict(revolute_branch=rb))
    a.validate()                                                            # the pose is still a usable model
    with pytest.raises(AuthorityError, match="winding not certified"):
        require_dynamics_ready(a, "t21")


def _authority(q, valid=None, rb=None, ts=None):
    T = len(q)
    cams = {"cam_001": CameraEntry("cam_001", np.eye(3), np.eye(4), 640, 480, "synthetic")}
    return JointAuthority(joint_type="revolute", axis_world=np.array([0, 0, 1.0]), origin_world=np.zeros(3),
                          q=np.asarray(q, float), q_valid=np.ones(T, bool) if valid is None else valid,
                          reference_time_index=5, rgbd_frame_index=np.arange(T), source_frame_index=np.arange(T),
                          timestamp_s=_ts(T) if ts is None else ts, cameras=cams, q_sigma=np.full(T, 0.01),
                          derived_from={} if rb is None else dict(revolute_branch=rb))


def test_t22_authority_rejects_a_spike_and_round_trips_the_lifted_state_with_provenance(tmp_path):
    with pytest.raises(AuthorityError, match="REVOLUTE_BRANCH_DISCONTINUITY"):
        _authority(FRIDGE).validate()
    valid = np.ones(7, bool)
    q_new, rb = _revolute_branch_for_authority(FRIDGE, valid, _ts(7), 5, {})
    assert rb["source"] == "HISTORICAL_FIT_LIFTED_AT_AUTHORITY" and rb["integer_turns_here"] == {1: -1}
    a = _authority(q_new, rb=rb)
    aid = a.write(tmp_path / "a")
    b = JointAuthority.load(tmp_path / "a")
    assert b.authority_id() == aid
    np.testing.assert_array_equal(b.q, q_new)
    np.testing.assert_array_equal(b.q_valid, valid)
    np.testing.assert_array_equal(b.q_sigma, a.q_sigma)
    assert b.revolute_branch()["algorithm"] == ab.ALGORITHM_VERSION and b.winding_certified()
    assert aid != _authority(q_new).authority_id()                          # provenance is part of the identity


def test_t23_downstream_rates_from_the_repaired_state_match_ground_truth():
    rng = np.random.default_rng(23)
    t = _ts(90)
    q_gt = 1.1 * (1 - np.cos(2 * np.pi * t / t[-1]))
    qd_gt = np.gradient(q_gt, t)
    noise = 0.002
    q_obs = q_gt + rng.normal(0, noise, len(t))
    raw = q_obs + TP * (rng.random(len(t)) < 0.08) * rng.integers(-2, 3, len(t))
    L = ab.revolute_lift(raw - raw[0], np.ones(len(t), bool), t, 0)
    qd = np.gradient(L.q, t)
    tol = 6 * noise * 30 / np.sqrt(2) + 0.05                               # measured-noise envelope of a central FD
    assert np.max(np.abs(qd - qd_gt)) < tol
    assert np.max(np.abs(np.gradient(raw, t) - qd_gt)) > 50                 # the raw spikes would be 2 pi / dt


def test_t24_rest_to_rest_work_and_travel_have_no_artificial_turn():
    """The rest-to-rest model-free work W = sum Qbar_i dq_i (forceartgs_g9) differentiates the authority q: a single
    2 pi sample adds +-2 pi x the local effort; the lifted authority q gives the true work."""
    import types
    from forceartgs_g9.estimators.rest_to_rest_diagnostics import work_model_free
    t = _ts(50)
    q = np.r_[np.zeros(10), np.linspace(0, 0.8, 30), np.full(10, 0.8)]
    Q = np.r_[np.zeros(10), 2.0 + np.linspace(0, 3, 30), np.zeros(10)]     # effort rises while it moves
    bad = q.copy()
    bad[25] += TP
    L = ab.revolute_lift(bad, np.ones(len(q), bool), t, 0)
    np.testing.assert_allclose(L.q, q, atol=1e-12)
    ep = lambda qq: types.SimpleNamespace(t_q_s=t, q_obs=qq, q_sigma=np.full(50, 1e-3), force_t_s=t,  # noqa: E731
                                          force_Q=Q, force_sigma=None)
    w_true, w_bad, w_fix = (work_model_free(ep(x))["W_in"] for x in (q, bad, L.q))
    assert abs(w_fix - w_true) < 1e-12 and abs(w_bad - w_true) > 0.5
    trav = lambda x: float(np.sum(np.abs(np.diff(x))))                     # noqa: E731
    assert trav(bad) > 12 and abs(trav(L.q) - 0.8) < 1e-9


# =========================================================================== T25-T28 runs on scenes
def _cached_runs():
    """``FORCEARTGS_BRANCH_CHECK_RUNS``: discovery fit dirs (optionally ``<fit dir>=<scene root>``)."""
    out = []
    for item in filter(None, os.environ.get("FORCEARTGS_BRANCH_CHECK_RUNS", "").split(os.pathsep)):
        run, _, scene = item.partition("=")
        out.append((run, scene or None))
    return out or [(None, None)]


def _refit_cached(run, scene, out):
    """Re-run the fit from the cached track observations (no AllTracker / 3DGS) with the current code."""
    from estimotion_2part.joint_discovery.cli import run_discovery
    from estimotion_2part.joint_discovery.config import load_joint_discovery_config
    from estimotion_2part.joint_discovery.observations import load_scene_cameras
    obs = TrackObservations.load(run / "tracks_observations.npz")
    man = json.loads((run / "manifest.json").read_text())
    cfg = load_joint_discovery_config(man.get("config") or {"mode": "calibrated_joint_aware"})
    calibs, _ = load_scene_cameras(scene, list(obs.camera_ids))
    run_discovery(obs, calibs, cfg, out, scene=str(scene))
    return json.loads((out / "joint_candidates.json").read_text())


@pytest.mark.parametrize("run,scene", _cached_runs(), ids=lambda x: Path(x).parent.parent.name if x else "none")
def test_t25_t26_cached_run_refit_has_one_continuous_angle(run, scene, tmp_path):
    if run is None:
        pytest.skip("no cached discovery run given (set FORCEARTGS_BRANCH_CHECK_RUNS=<fit dir>[=<scene root>]"
                    f"{os.pathsep}...)")
    run = Path(run)
    scene = Path(scene or json.loads((run / "manifest.json").read_text())["scene"])
    old = json.loads((run / "joint_candidates.json").read_text())["candidates"].get("revolute")
    if old is None:
        pytest.skip(f"{run}: no revolute candidate")
    new = _refit_cached(run, scene, tmp_path / "fit")["candidates"]["revolute"]
    q_old, q_new = np.asarray(old["q"], float), np.asarray(new["q"], float)
    valid = np.asarray(new["q_valid"], bool)
    assert ab.max_step_violation(q_new, valid) <= np.pi
    rb = new["diagnostics"]["revolute_branch"]
    assert rb["status"] == "ACCEPTED", rb
    report = dict(run=str(run), scene=str(scene), max_step_old=ab.max_step_violation(q_old, np.isfinite(q_old)),
                  max_step_new=ab.max_step_violation(q_new, valid), branch=rb)
    (tmp_path / "summary.json").write_text(json.dumps(report, default=str))


@pytest.fixture(scope="module")
def large_turn_run(tmp_path_factory):
    from estimotion_2part.joint_discovery.cli import run_discovery
    sc = make_scene("revolute", seed=27, T=24, max_angle_deg=150.0, n_moving=90, dropout=0.05)
    cfg = JointDiscoveryConfig(mode="calibrated_joint_aware").validate()
    out = tmp_path_factory.mktemp("t27")
    run_discovery(sc.obs, sc.calibs, cfg, out, scene="synthetic")
    return sc, out


def test_t27_genuine_large_revolute_turn_keeps_type_axis_hinge_and_angle(large_turn_run):
    sc, out = large_turn_run
    cj = json.loads((out / "joint_candidates.json").read_text())
    c = cj["candidates"]["revolute"]
    ax = np.asarray(c["joint_axis_world"])
    assert np.degrees(np.arccos(min(1.0, abs(float(ax @ sc.gt_axis))))) < 2.0
    q = np.asarray(c["q"]) * np.sign(float(ax @ sc.gt_axis))
    gt = sc.gt_q - sc.gt_q[c["reference_time_index"]]
    assert np.max(np.abs(q - gt)) < 0.05 and np.ptp(gt) > np.radians(140)
    assert c["diagnostics"]["revolute_branch"]["status"] == "ACCEPTED"
    assert cj["revolute_branch_contract"]["sha256"] == ab.contract_sha256()


def test_t28_prismatic_and_static_scenes_get_no_fabricated_windings(tmp_path):
    from estimotion_2part.joint_discovery.cli import run_discovery
    cfg = JointDiscoveryConfig(mode="calibrated_joint_aware").validate()
    for kind, kw in (("prismatic", dict(max_disp_m=0.12)), ("revolute", dict(max_angle_deg=0.2))):
        sc = make_scene(kind, seed=28, T=14, **kw)
        out = tmp_path / f"{kind}_{kw}".replace(" ", "")
        run_discovery(sc.obs, sc.calibs, cfg, out, scene="synthetic")
        cj = json.loads((out / "joint_candidates.json").read_text())
        assert "revolute" not in str(cj["decision"]).lower()                # never a revolute from a branch spike
        c = cj["candidates"].get("revolute")
        if kind == "revolute":                                              # 0.2 deg: no motion proposal, no seed,
            assert c is None or np.max(np.abs(c["q"])) < np.radians(1)      # no fabricated angular trajectory
            continue
        rb = c["diagnostics"]["revolute_branch"]
        assert rb["n_solver_samples_corrected"] == 0 and not rb["em"]["seed"]["n_corrected"]
        assert rb["max_abs_lifted_step_rad"] < 0.5 and np.max(np.abs(c["q"])) < np.pi


# =========================================================================== T29-T34 system gates
def test_t29_cpu_and_cuda_solvers_agree():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    outs = []
    for dev in ("cpu", "cuda"):
        os.environ["FORCEARTGS_DISCOVERY_DEVICE"] = dev
        try:
            sc, cfg, P = _fit_problem(seed=29)
            outs.append(_run_fit("revolute", sc, P, sc.gt_q - sc.gt_q[0])[0])
        finally:
            os.environ.pop("FORCEARTGS_DISCOVERY_DEVICE", None)
    (c, g) = outs
    np.testing.assert_allclose(c[2], g[2], atol=1e-7)
    np.testing.assert_allclose(c[0], g[0], atol=1e-7)
    assert abs(c[-1]["cost"] - g[-1]["cost"]) <= 1e-7 * max(1, c[-1]["cost"])


def test_t30_contract_hash_invalidates_q_dependent_caches_and_keeps_old_outputs(tmp_path):
    import joint_aware_reconstruction as jar
    from estimotion_2part.joint_discovery import selection_admissibility as sadm
    src = ROOT / "estimotion_2part" / "joint_discovery"
    pkg = tmp_path / "jd"
    shutil.copytree(src, pkg, ignore=shutil.ignore_patterns("__pycache__"))
    h0 = ab.contract_sha256(pkg)
    assert h0 == ab.contract_sha256()
    (pkg / "angle_branch.py").write_text((pkg / "angle_branch.py").read_text() + "\n# edit\n")
    assert ab.contract_sha256(pkg) != h0
    assert sadm.selector_code_sha256(pkg) != sadm.selector_code_sha256(src)
    run = tmp_path / "fit"
    run.mkdir()
    (run / "joint_candidates.json").write_text(json.dumps(dict(candidates={})))       # pre-contract output
    assert not jar._branch_contract_current(run / "joint_candidates.json")
    (run / "joint_candidates.json").write_text(json.dumps(dict(revolute_branch_contract=ab.contract())))
    assert jar._branch_contract_current(run / "joint_candidates.json")
    (run / "joint_candidates.json").write_text(json.dumps(dict(candidates={})))
    jar._set_aside(run, "test")
    assert not run.exists() and any(p.name.startswith("fit") for p in tmp_path.iterdir() if p != pkg)
    import real_full_to_estimated_assets as rfa
    sel_dir = tmp_path / "run"
    sel_dir.mkdir()
    (sel_dir / "selection.json").write_text(json.dumps(dict(working_motion_model="revolute")))
    now = rfa.run_inputs(sel_dir)
    assert now["revolute_branch_contract"] == ab.contract_sha256()
    assert not rfa.same_inputs(dict(now, revolute_branch_contract="old"), now)


def test_t31_end_to_end_from_observations_to_a_loaded_authority(large_turn_run, tmp_path):
    from estimotion_2part.joint_discovery.integration_contract import authority_from_discovery
    from test_joint_multimodal_integration import fake_scene
    sc, out = large_turn_run
    scene = fake_scene(tmp_path, sc)
    a = authority_from_discovery(out, "revolute", scene, list(sc.calibs), decision_status="identified")
    rb = a.revolute_branch()
    assert rb["source"] == "FIT_UNDER_BRANCH_CONTRACT" and rb["fit_contract_sha256"] == ab.contract_sha256()
    assert rb["n_samples_corrected_here"] == 0 and a.winding_certified()
    aid = a.write(tmp_path / "auth")
    b = JointAuthority.load(tmp_path / "auth")
    assert b.authority_id() == aid and require_dynamics_ready(b) == "CONTINUOUS"
    np.testing.assert_allclose(ab.wrap_pi(np.diff(b.q)), np.diff(b.q), atol=1e-12)   # no step beyond pi


def test_t32_many_gaps_and_false_branches_solver_and_export_objectives_agree():
    rng = np.random.default_rng(32)
    ts = np.cumsum(rng.uniform(0.02, 0.06, 60))
    q_true = 0.8 * np.sin(2.3 * ts) + 0.5 * ts ** 2
    q_true -= q_true[0]
    obs = rng.random(60) > 0.3
    obs[0] = True
    plan = ab.interpolation_plan(obs, ts)
    free = np.flatnonzero(obs)[1:]
    P, _ = _bare_problem(ts, free, plan)
    qf = q_true[free] + TP * rng.integers(-3, 4, len(free))
    r_solver = P.prior_rows(torch.tensor(qf)).numpy()
    full = np.zeros(60)
    full[free] = qf
    L = ab.revolute_lift(full, obs, ts, 0)
    q_exp = ab.apply_plan(np.where(obs, L.q, 0.0), plan)
    np.testing.assert_allclose(q_exp[obs], q_true[obs], atol=1e-9)
    np.testing.assert_allclose(ab.temporal_prior_residuals(q_exp, ts, 50.0), r_solver, atol=1e-8)
    np.testing.assert_allclose(ab.wrap_pi(P.q_full(torch.tensor(qf)).numpy() - q_exp), 0, atol=1e-9)


def test_t33_increments_at_plus_minus_pi_are_finite_and_flagged():
    ts = _ts(6)
    q = np.array([0.0, np.pi, 2 * np.pi - 1e-4, 2.9, 0.3, 0.2])
    L = ab.revolute_lift(q, np.ones(6, bool), ts, 0)
    assert L.status == "AMBIGUOUS_WINDING" and np.isfinite(L.q).all()
    assert any("of +-pi" in r for g in L.diagnostics["ambiguous_gaps"] for r in g["reasons"])
    plan = ab.interpolation_plan(np.ones(6, bool), ts)
    P, _ = _bare_problem(ts, np.arange(1, 6), plan)
    qf = torch.tensor(q[1:])
    r = P.prior_rows(qf)
    J = torch.func.jacfwd(P.prior_rows)(qf)
    assert torch.isfinite(r).all() and torch.isfinite(J).all()


def test_t34_branch_contract_is_declared_for_downstream_readers():
    c = ab.contract()
    assert c["algorithm"] == ab.ALGORITHM_VERSION and len(c["sha256"]) == 64
    assert set(c["files"]) >= {"angle_branch.py", "torch_lsq.py", "geometry_fit.py", "frozen_joint_extension.py"}


# =========================================================================== whole pipeline: other angle producers
def test_t35_forcetwin_per_frame_hinge_angles_are_lifted_past_180_deg():
    from forceartgs_g9.forcetwin.kinematics_hypotheses import continuous_angle
    t = np.arange(40) / 30.0
    true = np.linspace(0.0, 4.0, 40)                          # a door opening past 180 deg
    principal = ab.wrap_pi(true)
    principal[0] = np.nan                                     # frame 0 is the reference (no per-frame angle)
    principal[[7, 8]] = np.nan                                # frames without enough tracks
    q, status = continuous_angle(principal, t)
    ok = np.isfinite(q)
    np.testing.assert_allclose(q[ok], true[ok], atol=1e-12)
    assert status == "CONTINUOUS" and np.isnan(q[0])
    assert np.max(np.abs(np.diff(principal[1:][np.isfinite(principal[1:])]))) > np.pi   # the bug this removes

