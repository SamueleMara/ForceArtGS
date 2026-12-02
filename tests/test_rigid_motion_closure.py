"""Rigid-motion closure before REVOLUTE vs PRISMATIC (FORCEARTGS_CODEX_RIGID_MOTION_CLOSURE_P0, KC01-KC22).

Synthetic tests build 3D track tables from exact rigid motions (no ground-truth label enters the selector: only the
tracks, the frozen candidate geometry and the camera rotation statistics), run the production closure
(``kinematic_closure.kinematic_closure_evidence``), feed its per-camera result into the production camera votes and the
single comparator. Real-data tests (KC18, KC19, KC22) run the production B3 path on the cached saved runs when they are
on this machine; KC17 (storage) and the sweep checks (KC20) are gated on their data / sweep directories.
"""
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from estimotion_2part.joint_discovery import kinematic_closure as kcm  # noqa: E402
from estimotion_2part.joint_discovery import selection_admissibility as sa  # noqa: E402
from estimotion_2part.joint_discovery.motion_field import PointTable  # noqa: E402
from estimotion_2part.joint_discovery.selection_admissibility import camera_consensus, camera_vote  # noqa: E402
from test_selection_admissibility import cam_row, camera, decide  # noqa: E402

KINDS = ("revolute", "prismatic")
CAMS = ("cam_001", "cam_002")
T = 36
BLOCKS = [list(range(b, min(b + 3, T))) for b in range(0, T, 3)]
HELD = [BLOCKS[i] for i in (1, 4, 7, 10)]
TRAIN_T = [t for t in range(T) if not any(t in h for h in HELD)]
BOUNDS = sorted({b[0] for i, b in enumerate(BLOCKS) if i not in (1, 4, 7, 10)} | {TRAIN_T[-1]})


class Tab(PointTable):
    """A PointTable with given 3D positions / sigma (what the production table holds after depth anchoring)."""

    def __init__(self, X, S, track_camera, camera_ids=CAMS):
        self.X, self.S = np.asarray(X, float), np.asarray(S, float)
        self.T, self.N = self.X.shape[:2]
        self.UV = np.full((self.T, self.N, 2), np.nan)
        self.track_camera = np.asarray(track_camera)
        self.obs = types.SimpleNamespace(camera_ids=list(camera_ids), track_camera=self.track_camera)


def rot(u, th):
    return kcm.rodrigues(np.asarray(u, float), th)


def patch(center, extent, n, rng):
    return np.asarray(center, float) + rng.uniform(-1, 1, (n, 3)) * np.asarray(extent, float)


def build(X0, motion, *, noise=(0.001, 0.001), spurious=None, outliers=None, seed=0, nT=T):
    """X0: (N,3) material points (first half cam_001, second half cam_002); motion(t, X0) -> X(t).
    spurious = dict(cam=i, axis=..., deg_per_frame=...): that camera's points are additionally rotated about their own
    centroid (a camera-specific rigid-fit artefact) -- a claimed rotation that is not a physical one."""
    rng = np.random.default_rng(seed)
    N = len(X0)
    tc = np.r_[np.zeros(N // 2, int), np.ones(N - N // 2, int)]
    X = np.stack([motion(t, X0) for t in range(nT)])
    if spurious is not None:
        k = tc == spurious["cam"]
        for t in range(nT):
            c = X[t, k].mean(0)
            X[t, k] = c + (X[t, k] - c) @ rot(spurious["axis"], np.radians(spurious["deg_per_frame"] * t)).T
    sig = np.array([noise[c] for c in tc])
    X = X + rng.normal(0, 1, X.shape) * sig[None, :, None]
    if outliers is not None:
        k = np.flatnonzero(tc == outliers["cam"])
        bad = rng.choice(k, int(outliers["fraction"] * len(k)), replace=False)
        for t in range(nT):
            X[t, bad] += rng.normal(0, outliers["jump_m"], (len(bad), 3))
    S = np.tile(sig, (nT, 1))
    return Tab(X, S, tc), dict(M_proposal=np.ones(N, bool), S_core=np.zeros(N, bool))


def ramp(total, nT=T):
    s = np.linspace(0, 1, nT)
    return total * (3 * s ** 2 - 2 * s ** 3)


def closure(tab, sup, cands, **kw):
    return kcm.kinematic_closure_evidence(tab, sup, kw.pop("bounds", BOUNDS), kw.pop("held", HELD), cands, **kw)


def cam_from(kc, rot_rows, tab=None):
    """Production camera votes on the closure: rot_rows {cid: (net_deg, detected, null_deg)}; with ``tab`` the camera's
    measured net travel (centroid, first -> last frame) is used, otherwise 0.1 m."""
    rows = {}
    for ci, (cid, (deg, det, null)) in enumerate(rot_rows.items()):
        tr = 0.1
        if tab is not None:
            k = tab.track_camera == CAMS.index(cid)
            tr = float(np.linalg.norm(tab.X[-1, k].mean(0) - tab.X[0, k].mean(0)))
        r = cam_row(rot_deg=deg, rot_detected=det, null_deg=null, ub=abs(deg) + 2, closure=None, trans=tr)
        r["closure"] = sa._closure_summary(kc["per_camera"][cid])
        rows[cid] = r
    votes = {k: camera_vote(r, 20.0) for k, r in rows.items()}
    return dict(per_camera=rows, votes=votes, consensus=camera_consensus(votes), implied_min_rotation_deg=20.0,
                kinematic_closure=dict(candidates=kc["candidates"], pooled=sa._closure_summary(kc["pooled"])))


def slide_scene(travel=0.1, u=(0, 1, 0), **kw):
    rng = np.random.default_rng(1)
    X0 = patch((0.6, 0.0, 0.3), (0.08, 0.06, 0.08), 400, rng)
    q = ramp(travel)
    u = np.asarray(u, float) / np.linalg.norm(u)
    return build(X0, lambda t, X: X + u * q[t], **kw), q, X0, u


def remote_fit(X0, u_slide, q_slide, dist=2.0, hinge_axis=(1, 0, 0)):
    """A 'fitted' revolute that mimics a slide: hinge line far away, tiny angle (chord law)."""
    c = X0.mean(0)
    a = np.asarray(hinge_axis, float)
    o = c - np.cross(a, u_slide) * dist
    return dict(axis=a, origin=o, q=q_slide / dist)


# ================================================================================================ KC01-KC04
@pytest.mark.parametrize("deg, radius, travel", [(46.0, 1.89, 0.056), (16.0, 1.89, 0.059), (43.0, 2.29, 0.047),
                                                 (38.0, 2.29, 0.071)], ids=["KC01", "KC02", "KC03", "KC04"])
def test_kc01_04_claimed_camera_rotation_vs_observed_travel_about_a_remote_hinge(deg, radius, travel):
    """Each camera interval: points rotated by deg/3 about their OWN centroid and translated travel/3 (what the dog
    cameras report); the fitted hinge line lies `radius` from the points. Inserting the camera's rotation about the
    hinge predicts 2 r sin(deg/2) of travel; the observed travel is a few cm -> INCONSISTENT_ROTATION; R cannot win."""
    rng = np.random.default_rng(0)
    X0 = patch((0.0, 0.0, 0.0), (0.06, 0.06, 0.04), 300, rng)
    ax, u = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    n = 4

    def motion(t, X):
        c = X.mean(0)
        return c + (X - c) @ rot(ax, np.radians(deg) * t / (n - 1)).T + u * travel * t / (n - 1)
    tab, sup = build(X0, motion, noise=(0.001, 0.001), nT=n)
    hinge_o = X0.mean(0) - np.array([0, 0, radius])                 # hinge line along x, `radius` below the points
    cands = dict(revolute=dict(axis=ax, origin=hinge_o, q=np.linspace(0, travel / radius, n)),
                 prismatic=dict(axis=u, origin=None, q=np.linspace(0, travel, n)))
    one = kcm.interval_closure(tab.X[0], tab.X[n - 1], np.full(tab.N, np.sqrt(2) * 0.001), cands, 0, n - 1)
    assert one["camera_rotation_deg"] == pytest.approx(deg, abs=0.5)
    pred = 2 * radius * np.sin(np.radians(deg) / 2)
    assert one["camera_rotation_predicted_travel_median_m"] == pytest.approx(pred, rel=0.1)   # 46 deg: ~1.48 m
    assert one["observed_travel_median_m"] < 0.2 * pred
    assert one["chord_implied_rotation_median_deg"] < 3.0                    # angle the hinge allows: ~1-2 deg
    kc = closure(tab, sup, cands, bounds=list(range(n)), held=[])
    for cid in CAMS:
        assert kc["per_camera"][cid]["camera_rotation"]["verdict"] == "FAIL", kc["per_camera"][cid]["camera_rotation"]
    cam = cam_from(kc, {c: (deg, True, 0.3 * deg) for c in CAMS})
    assert {v["rotation"] for v in cam["votes"].values()} == {"INCONSISTENT_ROTATION"}
    assert cam["consensus"]["rotation"] == "INCONSISTENT_ROTATION"
    d = decide(rotation_detected=True, axis_ok=True, net=deg, cam=cam, fit_verdict="CONTRADICTED",
               field_verdict="WEAK", d10=radius, half=0.36 if radius < 2 else 0.336)
    assert d.working_motion_model == "prismatic"
    assert "HINGE_ASSEMBLY_CONTRADICTED" in d.rejected_candidates["revolute"]
    assert "CAMERA_CONFIRMED_ROTATION" not in (d.rejected_candidates.get("prismatic") or [])
    assert d.camera_evidence["votes"]["cam_001"]["rotation_measured"]["net_deg"] == deg      # original angle kept


# ================================================================================================ KC05
def door_scene(total_deg=25.0, noise=(0.001, 0.001), seed=2):
    rng = np.random.default_rng(seed)
    X0 = np.c_[rng.uniform(0.27, 0.45, 400), rng.uniform(-0.01, 0.01, 400), rng.uniform(0.0, 0.4, 400)]
    q = np.radians(ramp(total_deg))
    z = np.array([0, 0, 1.0])
    tab, sup = build(X0, lambda t, X: X @ rot(z, q[t]).T, noise=noise, seed=seed)
    interface = np.c_[rng.uniform(-0.01, 0.01, 150), rng.uniform(-0.01, 0.01, 150), rng.uniform(0, 0.4, 150)]
    chord = (X0.mean(0) @ rot(z, q[-1]).T) - X0.mean(0)
    u = chord / np.linalg.norm(chord)
    qp = np.array([((X0.mean(0) @ rot(z, qq).T) - X0.mean(0)) @ u for qq in q])
    return tab, sup, q, X0, interface, dict(prismatic=dict(axis=u, origin=None, q=qp))


def test_kc05_door_rotation_closes_about_its_hinge_and_tangential_force_cannot_flip_it():
    tab, sup, q, X0, itf, pc = door_scene()
    cands = dict(revolute=dict(axis=[0, 0, 1.0], origin=[0.0, 0.0, 0.0], q=q), **pc)
    kc = closure(tab, sup, cands, interface_points=itf)
    for cid in CAMS:
        assert kc["per_camera"][cid]["camera_rotation"]["verdict"] == "PASS"
        assert kc["per_camera"][cid]["r_fit_heldout"]["verdict"] == "PASS"
    rows = [r for r in kc["rows"] if r["group"] == "cam_001" and r["split"] == "train"]
    assert 0.27 <= np.median([r["hinge_radial_distance_median_m"] for r in rows]) <= 0.45
    assert kc["candidates"]["revolute"].get("restricted_refit") is None      # a valid hinge is never refitted
    cam = cam_from(kc, {c: (25.0, True, 1.0) for c in CAMS}, tab=tab)
    assert cam["consensus"]["rotation"] == "ROTATION"
    d = decide(rotation_detected=True, axis_ok=True, net=25.0, cam=cam, d10=0.005,
               force=dict(status="FAVOURS_PRISMATIC", reason="tangential push"))
    assert d.working_motion_model == "revolute" and d.physical_joint_status == "IDENTIFIED_REVOLUTE"
    assert d.candidate_evidence["revolute"]["checks"]["kinematic_closure"]["verdict"] == "PASS"
    assert "CAMERA_CONFIRMED_ROTATION" in d.rejected_candidates["prismatic"]


# ================================================================================================ KC06, KC11, KC16
def test_kc06_true_slide_with_camera_specific_noise_and_one_spurious_rotation_is_prismatic():
    (tab, sup), q, X0, u = slide_scene(noise=(0.001, 0.003), spurious=dict(cam=1, axis=(1, 0, 0), deg_per_frame=0.5))
    cands = dict(revolute=remote_fit(X0, u, q), prismatic=dict(axis=u, origin=None, q=q))
    kc = closure(tab, sup, cands)
    assert kc["per_camera"]["cam_002"]["camera_rotation"]["verdict"] == "FAIL"
    assert kc["per_camera"]["cam_001"]["p_fit_heldout"]["verdict"] == "PASS"
    cam = cam_from(kc, {"cam_001": (0.2, False, 1.0), "cam_002": (17.5, True, 2.0)})
    assert cam["votes"]["cam_002"]["rotation"] == "INCONSISTENT_ROTATION"
    d = decide(rotation_detected=True, axis_ok=True, net=8.0, cam=cam, fit_verdict="CONTRADICTED", d10=2.0, half=0.15)
    assert d.working_motion_model == "prismatic"
    assert not (d.rejected_candidates.get("prismatic") or [])


def test_kc11_two_cameras_agreeing_on_large_fake_angles_cannot_certify_a_hinge():
    (tab, sup), q, X0, u = slide_scene(spurious=None)
    # both cameras' points carry the SAME fake rotation about their own centroids (shared calibration artefact)
    for k in (0, 1):
        m = tab.track_camera == k
        for t in range(T):
            c = tab.X[t, m].mean(0)
            tab.X[t, m] = c + (tab.X[t, m] - c) @ rot((1, 0, 0), np.radians(1.2 * t)).T
    cands = dict(revolute=remote_fit(X0, u, q), prismatic=dict(axis=u, origin=None, q=q))
    kc = closure(tab, sup, cands)
    cam = cam_from(kc, {c: (42.0, True, 10.0) for c in CAMS})
    assert cam["consensus"]["rotation"] == "INCONSISTENT_ROTATION"            # a 2-camera majority is not enough
    rs = sa.rotation_status(dict(rotation_detected=True), dict(axis_identifiable=True), cam)
    assert rs["status"] == "KINEMATICALLY_INCONSISTENT" and not rs["measured"] and rs["discounted"]
    d = decide(rotation_detected=True, axis_ok=True, net=42.0, cam=cam, fit_verdict="CONTRADICTED", d10=2.0, half=0.15)
    assert d.physical_joint_status != "IDENTIFIED_REVOLUTE" and d.working_motion_model == "prismatic"


def test_kc16_outlier_tracks_are_rejected_before_any_rotation_is_credited():
    (tab, sup), q, X0, u = slide_scene(outliers=dict(cam=1, fraction=0.15, jump_m=0.05))
    cands = dict(revolute=remote_fit(X0, u, q), prismatic=dict(axis=u, origin=None, q=q))
    kc = closure(tab, sup, cands)
    pc = kc["per_camera"]["cam_002"]
    assert pc["claimed_rotation_deg"] < 3.0                                   # RANSAC/IRLS inliers: no fake rotation
    assert pc["p_fit_heldout"]["verdict"] == "PASS"
    cam = cam_from(kc, {"cam_001": (0.3, False, 1.0), "cam_002": (pc["claimed_rotation_deg"], False, 3.0)})
    assert "ROTATING" not in {v["rotation"] for v in cam["votes"].values()}


# ================================================================================================ KC07, KC15
def test_kc07_true_rotation_with_a_wrong_fitted_remote_hinge_is_assessed_by_a_restricted_refit():
    tab, sup, q, X0, itf, pc = door_scene(total_deg=30.0, noise=(0.0007, 0.0007))
    wrong_o = np.array([-1.5, 0.0, 0.0])                                      # fitted hinge 1.5 m off the interface
    cands = dict(revolute=dict(axis=[0, 0, 1.0], origin=wrong_o, q=q * 0.2), **pc)
    kc = closure(tab, sup, cands, interface_points=itf, hinge_contradicted=True)
    rr = kc["candidates"]["revolute"]["restricted_refit"]
    assert rr is not None and np.linalg.norm(np.asarray(rr["origin"])[:2]) < 0.05   # refit hinge on the interface
    assert rr["supported"]["verdict"] == "PASS", rr["supported"]
    for cid in CAMS:
        assert kc["per_camera"][cid]["camera_rotation"]["verdict"] == "FAIL"      # vs the WRONG fitted hinge
    cam = cam_from(kc, {c: (30.0, True, 1.0) for c in CAMS}, tab=tab)
    assert cam["consensus"]["rotation"] == "ROTATION"                          # via the restricted refit hinge
    d = decide(rotation_detected=True, axis_ok=True, net=30.0, cam=cam, fit_verdict="CONTRADICTED", d10=1.5, half=0.3)
    assert d.working_motion_model == "revolute"                                 # P is not declared by default
    assert d.physical_joint_status == "TYPE_UNOBSERVABLE" and not d.physics_joint_export_ready
    assert "R_FIT_INVALID_RESTRICTED_REFIT" in d.failure_codes


def test_kc15_external_pivot_with_kinematic_support_is_not_rejected_by_a_radius_rule():
    rng = np.random.default_rng(3)
    X0 = patch((1.0, 0.0, 0.2), (0.06, 0.02, 0.1), 400, rng)                 # material 1 m from the pivot
    q = np.radians(ramp(30.0))
    z = np.array([0, 0, 1.0])
    tab, sup = build(X0, lambda t, X: X @ rot(z, q[t]).T, noise=(0.0005, 0.0005))
    cands = dict(revolute=dict(axis=z, origin=[0, 0, 0.0], q=q), prismatic=dict(axis=[0, 1.0, 0], origin=None,
                                                                                q=q * 1.0))
    kc = closure(tab, sup, cands)
    assert all(kc["per_camera"][c]["camera_rotation"]["verdict"] == "PASS" for c in CAMS)
    assert all(kc["per_camera"][c]["translation"]["verdict"] == "FAIL" for c in CAMS)   # material: not a slide
    cam = cam_from(kc, {c: (30.0, True, 1.0) for c in CAMS}, tab=tab)
    d = decide(rotation_detected=True, axis_ok=True, net=30.0, cam=cam, fit_verdict="CONTRADICTED", d10=0.95,
               field_verdict="CONTRADICTED", half=0.12)                       # 8 half-diagonals off the interface
    assert d.working_motion_model == "revolute"
    assert "HINGE_ASSEMBLY_CONTRADICTED" not in (d.rejected_candidates.get("revolute") or [])
    assert "external pivot" in d.candidate_evidence["revolute"]["checks"]["assembly_geometry"]["reason"]


# ================================================================================================ KC08
def test_kc08_base_nudge_does_not_contaminate_closure_after_base_frame_compensation():
    (tab, sup), q, X0, u = slide_scene()
    th = np.radians(np.linspace(0, 3.0, T))                                   # base nudge: 3 deg about z, 1 cm shift
    Rb = np.stack([rot((0, 0, 1), a) for a in th])
    pb = np.c_[np.zeros(T), np.linspace(0, 0.01, T), np.zeros(T)]
    world = tab.X.copy()
    for t in range(T):
        world[t] = tab.X[t] @ Rb[t].T + pb[t]
    cands = dict(revolute=remote_fit(X0, u, q), prismatic=dict(axis=u, origin=None, q=q))
    w = closure(Tab(world, tab.S, tab.track_camera), sup, cands)
    comp = world.copy()
    for t in range(T):                                                        # what base_frame_table applies
        comp[t] = (world[t] - pb[t]) @ Rb[t]
    b = closure(Tab(comp, tab.S, tab.track_camera), sup, cands)
    cw, cb = (x["per_camera"]["cam_001"]["claimed_rotation_deg"] for x in (w, b))
    assert cw > 2.5 and cb < cw - 1.5, (cw, cb)                              # the nudge's 3 deg is gone
    assert all(b["per_camera"][c]["p_fit_heldout"]["verdict"] == "PASS" for c in CAMS)
    src = (ROOT / "estimotion_2part/joint_discovery/selection_v2.py").read_text()
    assert "base_frame_table(PointTable(full_obs, noise, calibs), full_obs" in src   # the closure table is base frame


# ================================================================================================ KC09, KC10
def test_kc09_inadequate_support_timestamps_or_uncertainty_abstain():
    (tab, sup), q, X0, u = slide_scene()
    cands = dict(revolute=remote_fit(X0, u, q), prismatic=dict(axis=u, origin=None, q=q))
    rng = np.random.default_rng(7)                                             # all tracks inside one 5 cm voxel
    Xs = patch((0.625, 0.025, 0.325), (0.006, 0.006, 0.006), 400, rng)
    few, _ = build(Xs, lambda t, X: X + u * q[t])
    kc = closure(few, sup, cands)
    assert all(kc["per_camera"][c]["camera_rotation"]["verdict"] == "ABSTAIN" for c in CAMS)
    bad_q = dict(cands, prismatic=dict(axis=u, origin=None, q=q[:-1]))
    kq = closure(tab, sup, bad_q)
    assert "TIME_MISALIGNED" in kq["time_alignment"]["prismatic"]
    assert all(kq["per_camera"][c]["p_fit_heldout"]["verdict"] == "ABSTAIN" for c in CAMS)
    nos = Tab(tab.X, np.full_like(tab.S, np.nan), tab.track_camera)
    kn = closure(nos, sup, cands)
    assert all(kn["per_camera"][c]["r_fit_heldout"]["verdict"] == "ABSTAIN" for c in CAMS)
    cam = cam_from(kn, {c: (0.5, False, 10.0) for c in CAMS})                 # cameras without hinge power either
    d = decide(implied=2.0, ub=1.5, mdr=1.2, ratio=5.0, fit_verdict="WEAK", cam=cam)
    assert d.working_motion_model in KINDS and d.physical_confidence == "LOW" and not d.physics_joint_export_ready


def test_kc10_identical_points_intervals_and_holdouts_for_P_and_R_force_mismatch_errors():
    (tab, sup), q, X0, u = slide_scene()
    cands = dict(revolute=remote_fit(X0, u, q), prismatic=dict(axis=u, origin=None, q=q))
    kc = closure(tab, sup, cands)
    for r in kc["rows"]:
        assert {"R_FIT", "P_FIT", "K", "T"} <= set(r["hyp"])                  # every hypothesis on ONE track set
    held = sorted({(r["frame_a"], r["frame_b"]) for r in kc["rows"] if r["split"] == "heldout"})
    assert held == sorted((min(b), max(b)) for b in HELD)
    assert kc["per_camera"]["cam_001"]["paired_heldout"]["R_FIT_vs_P_FIT"]["n_intervals"] == len(HELD)
    from estimotion_2part.joint_discovery.observations import FrameMap
    fm = FrameMap(np.arange(T), np.arange(T), np.arange(T) / 10.0, provenance="t")
    with pytest.raises(ValueError, match="F has 35 rows"):
        sa.check_alignment(fm, F=np.zeros((T - 1, 3)), q_prismatic=q)


# ================================================================================================ KC12-KC14
def test_kc12_both_candidates_fail_closure_still_one_working_type_never_certified():
    rows = {c: cam_row(rot_deg=0.3, null_deg=1.0, ub=1.0) for c in CAMS}
    d = decide(cam=camera(rows, r_closure="FAIL", p_closure="FAIL"))
    assert d.working_motion_model in KINDS and d.physical_joint_status == "TYPE_UNOBSERVABLE"
    assert not d.physics_joint_export_ready and d.working_model_is_approximation
    assert "R_CLOSURE_FAILED" in d.rejected_candidates["revolute"]
    assert "P_CLOSURE_FAILED" in d.rejected_candidates["prismatic"]


def test_kc13_only_R_closes_and_P_fails_translation_closure_is_revolute():
    rows = {c: cam_row(rot_deg=20, rot_detected=True) for c in CAMS}
    d = decide(rotation_detected=True, axis_ok=True, net=20, cam=camera(rows, r_closure="PASS", p_closure="FAIL"))
    assert d.working_motion_model == "revolute"
    assert "P_CLOSURE_FAILED" in d.rejected_candidates["prismatic"]


def test_kc14_only_P_closes_and_R_fails_closure_is_prismatic():
    rows = {c: cam_row(rot_deg=0.2, null_deg=0.5, ub=0.8, trans=0.2) for c in CAMS}
    d = decide(cam=camera(rows, r_closure="FAIL", p_closure="PASS", pooled="ABSTAIN"), fit_verdict="WEAK")
    assert d.working_motion_model == "prismatic"
    assert "R_CLOSURE_FAILED" in d.rejected_candidates["revolute"]


# ================================================================================================ rule hygiene
def test_no_half_diagonal_cutoff_and_no_vote_from_an_angle_beyond_the_null_alone():
    assert "remote_hinge_ratio" not in sa.DEFAULTS
    v = camera_vote(cam_row(rot_deg=46, rot_detected=True, null_deg=15.6, closure=None))
    assert v["rotation"] == "ABSTAIN" and "never confirms" in v["rotation_reason"]
    unstable = cam_row(rot_deg=16, rot_detected=True, null_deg=13.4, closure="PASS")
    unstable["rotation"]["axis_identifiable"] = False
    assert camera_vote(unstable)["rotation"] == "ABSTAIN"
    assert "kinematic_closure.py" in sa.SELECTOR_FILES


# ================================================================================================ KC17-KC22 (real data)
RESULTS = Path("/media/samuelemara/Extreme SSD/Samuele/results_28_11_26")
REAL = {k: next(iter(sorted((RESULTS / "forceartgs_joint_aware").glob(f"{p}*_full"))), None)
        if (RESULTS / "forceartgs_joint_aware").is_dir() else None
        for k, p in (("dog", "dog_2026"), ("robot_dog", "final_robot_dog"), ("fridge", "final_red_fridge"))}


@pytest.fixture(scope="module")
def real_b3(tmp_path_factory):
    if not all(REAL.values()):
        pytest.skip("cached real runs (results_28_11_26) not on this machine")
    from estimotion_2part.joint_discovery.offline_reselect import reselect_one
    out = {}
    for k, run in REAL.items():
        d = tmp_path_factory.mktemp(k)
        out[k] = (reselect_one(run, d, log=lambda *a: None), d)
    return out


@pytest.mark.parametrize("scene, claims", [("dog", (46.4, 15.9)), ("robot_dog", (43.0, 37.7))])
def test_kc18_real_dog_and_robot_dog_are_prismatic_with_angle_vs_travel_diagnostics(real_b3, scene, claims):
    r, d = real_b3[scene]
    B3 = r["B3"]
    assert B3["working_motion_model"] == "prismatic" and r["authority"]["types_match"]
    assert "HINGE_ASSEMBLY_CONTRADICTED" in B3["rejected_candidates"]["revolute"]
    comp = json.loads((d / "candidate_physical_comparison.json").read_text())
    votes = []
    for cid, deg in zip(CAMS, claims):
        pc = comp["per_camera"][cid]
        assert pc["claimed_net_rotation_deg"] == pytest.approx(deg, abs=0.1)
        assert pc["closure"]["camera_rotation"]["verdict"] != "PASS"       # never a consistent rotation
        assert pc["vote"]["rotation"] in ("INCONSISTENT_ROTATION", "ABSTAIN")
        assert pc["angle_compatible_with_travel_about_fitted_hinge_deg"] < 4.0
        assert pc["travel_predicted_by_claimed_angle_about_fitted_hinge_m"] > 9 * pc["measured_net_travel_m"]
        votes.append(pc["vote"]["rotation"])
    assert "INCONSISTENT_ROTATION" in votes                                  # >= 1 camera resolves the mismatch
    if scene == "robot_dog":                                                 # both CI lower bounds ~15 deg -> ~0.6 m
        assert votes == ["INCONSISTENT_ROTATION", "INCONSISTENT_ROTATION"]
    assert (d / "kinematic_closure_per_camera.csv").is_file()


def test_kc19_real_fridge_stays_revolute_by_displacement_closure(real_b3):
    r, d = real_b3["fridge"]
    B3 = r["B3"]
    assert (B3["working_motion_model"], B3["physical_joint_status"]) == ("revolute", "IDENTIFIED_REVOLUTE")
    comp = json.loads((d / "candidate_physical_comparison.json").read_text())
    for cid in CAMS:
        assert comp["per_camera"][cid]["closure"]["camera_rotation"]["verdict"] == "PASS"
        assert comp["per_camera"][cid]["closure"]["r_fit_heldout"]["verdict"] == "PASS"
        assert 0.1 < comp["per_camera"][cid]["fitted_hinge_radial_distance_median_m"] < 0.6
    assert comp["hinge_vs_interface"]["fit_d10_to_interface_m"] < 0.1


def test_kc22_select_b3_authority_carry_the_same_type_axis_and_q(real_b3):
    for k, (r, d) in real_b3.items():
        rep = r["authority"]
        assert rep["types_match"] and rep["v2_equals_b3"], k
        acc = REAL[k] / "multimodal_refine" / "accepted"
        c = json.loads((acc / "joint_candidates.json").read_text())["candidates"][rep["selected_working_type"]]
        ax = np.asarray(c["joint_axis_world"], float)
        ang = np.degrees(np.arccos(min(1.0, abs(ax @ np.asarray(rep["authority"]["axis_world"])) / np.linalg.norm(ax))))
        assert ang < 1e-3, (k, ang)
        assert rep["authority"]["q_span"] == pytest.approx(float(np.ptp(np.asarray(c["q"], float))), rel=1e-6)


def test_kc17_storage_production_b3_is_prismatic():
    run = os.environ.get("FORCEARTGS_STORAGE_RUN")
    if not run:
        pytest.skip("storage drawer cached run not on this machine (set FORCEARTGS_STORAGE_RUN=<..._full run dir>)")
    from estimotion_2part.joint_discovery.offline_reselect import reselect_one
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        r = reselect_one(Path(run), Path(td), log=lambda *a: None)
        assert r["B3"]["working_motion_model"] == "prismatic" and r["authority"]["types_match"]
        assert r["B3"]["rejected_candidates"].get("revolute")


@pytest.mark.skipif(not os.environ.get("FORCEARTGS_CLOSURE_SWEEP"), reason="set FORCEARTGS_CLOSURE_SWEEP=<sweep dir>")
def test_kc20_ten_object_sweep_outputs_and_coverage():
    d = Path(os.environ["FORCEARTGS_CLOSURE_SWEEP"])
    cov = json.loads((d / "coverage_summary.json").read_text())
    assert cov["n_pipeline_error"] == 0 and cov["n_decided"] == cov["n_found"] and cov["all_v2_eq_b3_eq_authority"]
    for obj in (d / "per_object").iterdir():
        for f in ("decision.json", "candidate_physical_comparison.json", "kinematic_closure_per_camera.csv",
                  "replay_integration_check.json"):
            assert (obj / f).is_file(), (obj.name, f)
        assert json.loads((obj / "decision.json").read_text())["working_motion_model"] in KINDS
    md = (d / "sweep_decisions.md").read_text()
    assert "before (previous sweep)" in md and "camera rotation vote" in md


def test_kc21_stale_bundles_and_selector_edits_invalidate_cached_decisions(tmp_path, monkeypatch):
    from estimotion_2part.joint_discovery import force_guided_selection as fgs
    v2 = tmp_path / "v2"
    own = v2 / "physical_evidence"
    own.mkdir(parents=True)
    for f in ("per_camera_motion.json", "contact_path_evidence.json"):
        (own / f).write_text("{}")
    (own / "bundle_manifest.json").write_text(json.dumps(dict(schema="forceartgs.physical_evidence_bundle/v1")))
    with pytest.raises((ValueError, FileNotFoundError)):
        sa.load_bundle(own)
    called = []
    monkeypatch.setattr(fgs, "build_evidence_bundle", lambda *a, **k: called.append(1) or tmp_path / "rebuilt")
    assert fgs.ensure_evidence_bundle("s", tmp_path, v2, tmp_path / "new", log=lambda *a: None) == tmp_path / "rebuilt"
    assert called == [1]                                                     # a v1 bundle is rebuilt, never reused
    pkg = tmp_path / "pkg"
    import shutil
    shutil.copytree(Path(sa.__file__).parent, pkg, ignore=shutil.ignore_patterns("__pycache__"))
    h0 = sa.selector_code_sha256(root=pkg)
    (pkg / "kinematic_closure.py").write_text((pkg / "kinematic_closure.py").read_text() + "\n# edit\n")
    assert sa.selector_code_sha256(root=pkg) != h0


def test_translation_like_rotation_about_a_contradicted_hinge_does_not_reject_the_slide():
    """Robot-dog case: small per-interval rotations that close about the fitted hinge 2.3 m away only in its tiny-angle
    limit, while a pure translation closes the same displacements -> TRANSLATION_LIKE, discounted."""
    (tab, sup), q, X0, u = slide_scene()
    cands = dict(revolute=remote_fit(X0, u, q, dist=2.3), prismatic=dict(axis=u, origin=None, q=q))
    kc = closure(tab, sup, cands)
    assert all(kc["per_camera"][c]["translation"]["verdict"] == "PASS" for c in CAMS)
    cam = camera({c: cam_row(rot_deg=40, rot_detected=True, null_deg=12.0) for c in CAMS}, pooled="PASS")
    for c in CAMS:
        cam["per_camera"][c]["closure"]["translation"] = kc["per_camera"][c]["translation"]
    cam["kinematic_closure"]["pooled"]["translation"] = kc["pooled"]["translation"]
    rs = sa.rotation_status(dict(rotation_detected=True), dict(axis_identifiable=True), cam, hinge_contradicted=True)
    assert rs["status"] == "TRANSLATION_LIKE" and not rs["measured"]
    d = decide(rotation_detected=True, axis_ok=True, net=40, cam=cam, fit_verdict="CONTRADICTED", field_verdict="WEAK",
               d10=2.29, half=0.34)
    assert d.working_motion_model == "prismatic" and d.decision_basis.startswith("TIER 1")
    assert not (d.rejected_candidates.get("prismatic") or []) and "ROTATION_TRANSLATION_LIKE" in d.failure_codes
