"""Unified physical REVOLUTE-vs-PRISMATIC decision (FORCEARTGS_CODEX_UNIFIED_PHYSICAL_JOINT_DECISION, section 10).

D01-D26, D32, D34: the single comparator ``physical_selection.compare_physical_joint_candidates`` (via the public
``select_physical_joint`` wrapper) and the independent checks of ``selection_admissibility``. Evidence records are
built from the same fields the production v2 stage writes; nothing here reads a ground-truth joint label.
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from estimotion_2part.joint_discovery import selection_admissibility as sa_mod  # noqa: E402
from estimotion_2part.joint_discovery.observations import FrameMap  # noqa: E402
from estimotion_2part.joint_discovery.physical_selection import PhysicalDecision, select_physical_joint  # noqa: E402
from estimotion_2part.joint_discovery.selection_admissibility import (camera_consensus, camera_vote,  # noqa: E402
                                                                      check_alignment, contact_path_evidence,
                                                                      force_support, rotation_status)

KINDS = ("revolute", "prismatic")


# ------------------------------------------------------------------------------------------------ evidence builders
def cam_row(rot_deg=0.0, rot_detected=False, null_deg=1.0, ub=None, trans=0.1, tnull=0.005, axis=(0, 0, 1),
            n_tracks=200, n_iv=6, tvec=(1, 0, 0), closure="PASS"):
    """``closure``: verdict of the camera's rigid-motion closure (its rotation inserted about the frozen hinge vs the
    measured 3D travel of the same tracks); None = no closure evidence."""
    tv = np.asarray(tvec, float)
    tv = (tv / np.linalg.norm(tv) * trans).tolist()
    return dict(status="OK", n_moving_tracks=n_tracks, n_valid_intervals=n_iv,
                rotation=dict(detected=rot_detected, net_deg=rot_deg, ci95_deg=[rot_deg - 1, rot_deg + 1],
                              upper_bound_deg=abs(rot_deg) + 1 if ub is None else ub, null_q95_deg=null_deg,
                              axis=list(axis), axis_identifiable=rot_detected),
                translation=dict(net_m=tv, norm_m=trans, null_q95_m=tnull),
                closure=None if closure is None else dict(camera_rotation=dict(
                    verdict=closure, reason=f"synthetic closure {closure}",
                    inconsistent_share=1.0 if closure == "FAIL" else 0.0, max_rho=50.0 if closure == "FAIL" else 1.0),
                    # a detected rotation that closes is material here: a pure translation fails to close it
                    translation=dict(verdict="FAIL" if (rot_detected and closure == "PASS") else "PASS")))


def _cl(v, cams=("cam_001",)):
    return dict(verdict=v, failing_cameras=list(cams) if v == "FAIL" else [],
                passing_cameras=list(cams) if v == "PASS" else [])


def camera(rows: dict, implied=20.0, r_closure="PASS", p_closure="PASS", pooled="PASS", refit=None):
    """Camera evidence with the candidate-level rigid-motion closure (held-out) the production bundle carries."""
    votes = {k: camera_vote(r, implied) for k, r in rows.items()}
    rc = dict(heldout=_cl(r_closure, rows), train=_cl(r_closure, rows))
    if refit is not None:
        rc["restricted_refit"] = dict(supported=_cl(refit, rows), heldout=_cl(refit, rows),
                                      camera_rotation=_cl(refit, rows), origin=[0, 0, 0], axis=[0, 0, 1])
    return dict(per_camera=rows, votes=votes, consensus=camera_consensus(votes), implied_min_rotation_deg=implied,
                kinematic_closure=dict(candidates=dict(revolute=rc, prismatic=dict(heldout=_cl(p_closure, rows))),
                                       pooled=dict(camera_rotation=dict(verdict=pooled),
                                                   translation=dict(verdict="FAIL" if pooled == "PASS" else "PASS"))))


def evidence(*, rotation_detected=False, axis_ok=False, net=0.0, trans=0.1, tnull=0.005, inconsistent=False,
             hinge_ok=True, fit_verdict="SUPPORTED", field_verdict="SUPPORTED", d10=0.01, half=0.3, interface=True,
             guide=False, implied=20.0, ub=1.0, mdr=1.0, ratio=1.0, n_mov=200, heldout_pref="none",
             separation="INDISTINGUISHABLE", fit_axis=(0, 0, 1), p_axis=(1, 0, 0), cam=None, contact=None,
             force=None, discrimination=None):
    rot = dict(rotation_detected=rotation_detected, net_rotation_deg=net, net_rotation_ci95_deg=[net - 2, net + 2],
               rotation_upper_bound_deg=ub, net_centroid_translation_norm_m=trans,
               net_centroid_translation_m=[trans, 0.0, 0.0], per_camera={})
    itf = dict(status="OK", n_cameras=2) if interface else dict(status="ABSTAIN", reason="single camera")
    hstat = "OK" if interface else "ABSTAIN"
    return dict(
        motion_evidence=dict(rotation=rot, shared_axis=dict(axis=[0, 0, 1] if axis_ok else None,
                                                            axis_identifiable=axis_ok, axis_cone95_deg=2.0),
                             hinge=dict(status="OK" if hinge_ok else "HINGE_UNOBSERVABLE", line_sd_m=0.01),
                             null=dict(net_abs_rotation_q95_deg=mdr, net_translation_q95_m=tnull),
                             support_quality=dict(moving_over_static_residual=ratio)),
        model_fits=dict(revolute=dict(axis=list(fit_axis), origin=[0, 0, 0]), prismatic=dict(axis=list(p_axis))),
        common_support=dict(counts=dict(M_proposal=n_mov), consistency=dict(
            inconsistent=inconsistent, inconsistency_flags=["second rigid group (diagnostic)"] if inconsistent else [])),
        attachment_evidence=dict(interface=itf,
                                 hinge_field=dict(status=hstat, verdict=field_verdict, d10_to_interface_m=0.01),
                                 hinge_fit=dict(status=hstat, verdict=fit_verdict, d10_to_interface_m=d10,
                                                object_half_diag_m=half),
                                 guide=dict(verdict="GUIDE_ALIGNED" if guide else "NO_OBSERVABLE_GUIDE"),
                                 implied=dict(implied_min_rotation_deg=implied)),
        predictive_evidence=dict(separation=dict(status=separation, median_block_separation_over_sigma=0.3),
                                 heldout=dict(status="OK", preference=heldout_pref, bootstrap=dict(ci=[1, 2]))),
        robot_evidence=dict(contact=dict(status="PROPOSALS_ONLY", discrimination=discrimination or dict(status="ABSTAIN")),
                            force=dict(status="ABSTAIN"), force_guided=force),
        camera_evidence=cam, contact_path=contact)


def decide(**kw) -> PhysicalDecision:
    d = select_physical_joint(**evidence(**kw))
    assert d.working_motion_model in KINDS                                     # spec section 7 invariants
    assert not (d.physics_joint_export_ready and d.working_model_is_approximation)
    return d


def storage_like(**over):
    """Storage drawer case: remote fitted hinge (23.95 m from a reliable interface, half-diagonal 0.64 m), pooled
    rotation 'detected' only because two dirty cameras (most tracks) rotate; six clean cameras translate along the slide
    axis without rotation and have the power to see any hinge on the interface."""
    rows = {f"cam_{i:03d}": cam_row(rot_deg=0.3, null_deg=0.5, ub=0.8, trans=0.283, tnull=0.01, n_tracks=300)
            for i in range(1, 7)}
    rows.update({c: cam_row(rot_deg=6.0, rot_detected=True, null_deg=1.5, trans=0.27, tnull=0.02, n_tracks=1300,
                            axis=(0, 1, 0), closure="FAIL") for c in ("cam_000", "cam_007")})
    kw = dict(rotation_detected=True, axis_ok=True, net=3.0, fit_verdict="CONTRADICTED", field_verdict="CONTRADICTED",
              d10=23.95, half=0.64, implied=12.0, heldout_pref="revolute", separation="DISTINGUISHABLE",
              cam=camera(rows, implied=12.0))
    kw.update(over)
    return kw


# ================================================================================================ decision & geometry
def test_d01_remote_hinge_with_credible_assembly_and_coherent_slide_is_prismatic():
    d = decide(**storage_like())
    assert d.working_motion_model == "prismatic"
    assert "HINGE_ASSEMBLY_CONTRADICTED" in d.rejected_candidates["revolute"]      # no half-diagonal cutoff any more
    rh = d.evidence["remote_hinge"]
    assert rh["ratio_to_object"] == pytest.approx(23.95 / 0.64) and "no half-diagonal cutoff" in rh["rule"]
    assert set(d.camera_evidence["consensus"]["inconsistent_rotation"]) == {"cam_000", "cam_007"}
    assert d.candidate_evidence["prismatic"]["checks"]["camera_motion"]["verdict"] == "PASS"
    assert d.decision_path[0]["tier"] == 1


def test_d02_unobservable_or_contradicted_hinge_still_evaluates_the_slide():
    # a pooled rotation WITHOUT rigid-motion closure evidence is unverified: it neither backs R nor rotates the slide
    u = decide(rotation_detected=True, axis_ok=True, net=15, hinge_ok=False, fit_verdict="CONTRADICTED",
               field_verdict="CONTRADICTED", d10=0.9, half=0.3)
    assert u.working_motion_model == "prismatic" and "ROTATION_CLOSURE_UNVERIFIED" in u.failure_codes
    assert u.evidence["rotation_status"]["status"] == "POOLED_UNVERIFIED"
    # the same pooled rotation, kinematically closed about the hinge, rejects the slide too: both contradicted
    d = decide(rotation_detected=True, axis_ok=True, net=15, hinge_ok=False, fit_verdict="CONTRADICTED",
               field_verdict="CONTRADICTED", d10=0.9, half=0.3, cam=camera({}, pooled="PASS"))
    assert "prismatic" in d.candidate_evidence and d.candidate_evidence["prismatic"]["checks"]
    assert d.working_motion_model in KINDS
    assert d.physical_joint_status == "TYPE_UNOBSERVABLE"                      # no HINGE_UNOBSERVABLE -> R shortcut
    assert d.underlying_diagnosis == "MODEL_INCONSISTENT"                       # both contradicted, both reported
    assert set(d.rejected_candidates) == set(KINDS)


def test_d03_slide_rejected_by_camera_consistent_rotation_is_revolute():
    rows = {c: cam_row(rot_deg=20, rot_detected=True, null_deg=1.0, axis=(0, 0, 1)) for c in ("cam_001", "cam_002")}
    d = decide(rotation_detected=True, axis_ok=True, net=20, cam=camera(rows))
    assert (d.working_motion_model, d.physical_joint_status, d.physical_confidence) == \
        ("revolute", "IDENTIFIED_REVOLUTE", "HIGH")
    assert "CAMERA_CONFIRMED_ROTATION" in d.rejected_candidates["prismatic"]


def test_d04_both_candidates_fail_still_one_working_type_low_and_not_exportable():
    rows = {c: cam_row(rot_deg=20, rot_detected=True, axis=(0, 0, 1)) for c in ("cam_001", "cam_002")}
    d = decide(rotation_detected=True, axis_ok=True, net=20, cam=camera(rows), fit_verdict="CONTRADICTED",
               field_verdict="CONTRADICTED", d10=0.8, half=0.3,
               discrimination=dict(status="OK", rejected="revolute", favours="prismatic"))
    assert d.working_motion_model in KINDS and d.physical_confidence == "LOW"
    assert not d.physics_joint_export_ready and d.working_model_is_approximation
    assert d.underlying_diagnosis == "MODEL_INCONSISTENT"
    assert d.rejected_candidates["revolute"] and d.rejected_candidates["prismatic"]


def test_d05_support_inconsistent_compares_both_and_keeps_the_diagnostic():
    rows = {c: cam_row(rot_deg=25, rot_detected=True) for c in ("cam_001", "cam_002")}
    d = decide(inconsistent=True, rotation_detected=True, axis_ok=True, net=25, cam=camera(rows))
    assert d.working_motion_model == "revolute"
    assert "SUPPORT_INCONSISTENT" in d.failure_codes and d.underlying_diagnosis == "SUPPORT_INCONSISTENT"
    assert d.physical_confidence != "HIGH" and not d.physics_joint_export_ready


def test_d06_no_significant_motion_is_a_labelled_placeholder():
    d = decide(trans=0.001, tnull=0.004)
    assert d.working_motion_model == "prismatic" and d.physical_confidence == "LOW"
    assert d.underlying_diagnosis == "NO_SIGNIFICANT_MOTION"
    assert "FALLBACK_NO_IDENTIFIABLE_MOTION" in d.failure_codes
    assert d.selected_candidate is None and not d.physics_joint_export_ready


def test_d07_heldout_revolute_preference_cannot_select_a_rejected_remote_hinge():
    d = decide(**storage_like(heldout_pref="revolute", separation="DISTINGUISHABLE"))
    assert d.working_motion_model == "prismatic"
    assert d.candidate_evidence["revolute"]["checks"]["heldout_rgbd"]["verdict"] == "PASS"   # recorded, not decisive


def test_d08_indistinguishable_heldout_uses_geometry_and_cameras_before_parsimony():
    rows = {c: cam_row(rot_deg=18, rot_detected=True) for c in ("cam_001", "cam_002")}
    d = decide(rotation_detected=True, axis_ok=True, net=18, cam=camera(rows), heldout_pref="prismatic",
               separation="INDISTINGUISHABLE")
    assert d.working_motion_model == "revolute"
    assert d.candidate_evidence["prismatic"]["checks"]["heldout_rgbd"]["verdict"] == "ABSTAIN"
    tie = decide(implied=2.0, ub=1.5, mdr=1.2, ratio=5.0, fit_verdict="WEAK")   # nothing discriminates
    assert tie.working_motion_model == "prismatic" and "FALLBACK_NO_IDENTIFIABLE_MOTION" in tie.failure_codes
    assert tie.decision_path[-1]["rule"] == "parsimony"


def test_d09_real_nearby_hinge_stays_revolute_even_with_tangential_force():
    rows = {c: cam_row(rot_deg=30, rot_detected=True) for c in ("cam_001", "cam_002")}
    d = decide(rotation_detected=True, axis_ok=True, net=30, cam=camera(rows),
               force=dict(status="FAVOURS_PRISMATIC", reason="force aligned with the slide direction"))
    assert d.working_motion_model == "revolute" and d.physical_joint_status == "IDENTIFIED_REVOLUTE"
    assert d.candidate_evidence["prismatic"]["checks"]["force_support"]["verdict"] == "SUPPORTS"
    assert not d.physics_joint_export_ready and "FORCE_DISAGREES" in d.failure_codes


def _stick_segment(W_times, sig=0.001, mode="stick_hard", sid="s0"):
    return dict(segment_id=sid, model_time_indices=list(W_times), slip_mode=mode, state="contact_confirmed",
                confirmed=True, sigma_tcp_position_m=sig)


def _arc(radius, L, n=20, center=(0, 0, 0)):
    th = np.linspace(-L / (2 * radius), L / (2 * radius), n)
    return np.c_[radius * np.sin(th), radius * np.cos(th), np.zeros(n)] + np.asarray(center)


def test_d10_straight_path_rejects_a_nearby_arc_only_when_resolved():
    rng = np.random.default_rng(0)
    W = np.c_[np.linspace(-0.1, 0.1, 20), np.full(20, 0.3), np.zeros(20)] + rng.normal(0, 0.0005, (20, 3))
    near = dict(revolute=dict(axis=[0, 0, 1], origin=[0, 0, 0]))               # hinge 0.3 m away: sagitta 16.7 mm
    ok = contact_path_evidence([_stick_segment(range(20), sig=0.0005)], W, near)
    assert ok["per_candidate"]["revolute"]["status"] == "FAIL"
    assert ok["per_candidate"]["prismatic"]["status"] == "PASS"
    coarse = contact_path_evidence([_stick_segment(range(5), sig=0.05)], W[:5], near)  # low resolution
    assert coarse["per_candidate"]["revolute"]["status"] == "ABSTAIN"
    assert coarse["per_candidate"]["prismatic"]["status"] == "ABSTAIN"


def test_d11_huge_radius_arc_is_never_positive_hinge_evidence():
    W = _arc(32.1, 0.283, n=25)                                                 # remote hinge: sagitta 0.31 mm
    far = dict(revolute=dict(axis=[0, 0, 1], origin=[0, 0, 0]))
    ev = contact_path_evidence([_stick_segment(range(25), sig=0.002)], W, far)
    seg = ev["segments"][0]
    assert seg["predicted"]["revolute"]["predicted_sagitta_m"] == pytest.approx(0.283 ** 2 / (8 * 32.1), rel=0.05)
    assert ev["per_candidate"]["revolute"]["status"] == "ABSTAIN"


def test_d12_prismatic_without_usable_contact_never_passes_by_type():
    ev = contact_path_evidence([], None, dict(revolute=dict(axis=[0, 0, 1], origin=[0, 0, 0])))
    assert ev["per_candidate"]["prismatic"]["status"] == "ABSTAIN"
    no_alt = contact_path_evidence([_stick_segment(range(10), sig=0.001)],
                                   np.c_[np.linspace(0, 0.2, 10), np.zeros(10), np.zeros(10)], {})
    assert no_alt["per_candidate"]["prismatic"]["status"] == "ABSTAIN"


def test_d13_sliding_or_unknown_slip_gets_no_curvature_veto():
    W = _arc(0.2, 0.15)                                                          # strongly curved TCP path
    near = dict(revolute=dict(axis=[0, 0, 1], origin=[0, 0, 0]))
    for mode in ("sliding", "unknown"):
        ev = contact_path_evidence([_stick_segment(range(20), mode=mode)], W, near)
        assert ev["per_candidate"]["prismatic"]["status"] == "ABSTAIN", mode
        assert ev["segments"][0]["status"] == "ABSTAIN"


def test_d14_sticking_segments_are_scored_independently():
    a = _arc(0.3, 0.12, n=12)                                                    # two separate material points
    b = _arc(0.5, 0.12, n=12)
    W = np.r_[a, b]
    cand = dict(revolute=dict(axis=[0, 0, 1], origin=[0, 0, 0]))
    ev = contact_path_evidence([_stick_segment(range(12), sig=0.0003, sid="s0"),
                                _stick_segment(range(12, 24), sig=0.0003, sid="s1")], W, cand)
    segs = {s["segment_id"]: s for s in ev["segments"]}
    assert segs["s0"]["predicted"]["revolute"]["radius_m"] == pytest.approx(0.3, rel=0.02)
    assert segs["s1"]["predicted"]["revolute"]["radius_m"] == pytest.approx(0.5, rel=0.02)
    assert ev["per_candidate"]["revolute"]["status"] == "PASS"                  # each its own anchor and radius
    assert ev["per_candidate"]["prismatic"]["status"] == "FAIL"


def test_d15_remote_hinge_with_unavailable_interface_abstains():
    d = decide(**storage_like(interface=False))
    a = d.candidate_evidence["revolute"]["checks"]["assembly_geometry"]
    assert a["verdict"] == "ABSTAIN"
    assert "REMOTE_HINGE_DEGENERACY" not in (d.rejected_candidates.get("revolute") or [])


# ================================================================================================ cameras / force
def test_d16_six_clean_translation_cameras_defeat_two_dirty_rotation_cameras():
    kw = storage_like(fit_verdict="SUPPORTED", field_verdict="SUPPORTED", d10=0.01)    # no assembly help
    rows = kw["cam"]["per_camera"]
    tracks = {c: r["n_moving_tracks"] for c, r in rows.items()}
    dirty = tracks["cam_000"] + tracks["cam_007"]
    assert dirty / sum(tracks.values()) > 0.59                                   # the dirty cameras own the pool
    cc = kw["cam"]["consensus"]
    assert cc["rotation"] == "NO_ROTATION" and len(cc["not_rotating"]) == 6
    rs = rotation_status(dict(rotation_detected=True), dict(axis_identifiable=True), kw["cam"])
    assert rs["status"] == "DISPUTED" and not rs["measured"]
    d = decide(**kw)
    assert d.working_motion_model == "prismatic"


def test_d17_six_rotating_cameras_identify_revolute_despite_unequal_track_counts():
    rows = {f"cam_{i:03d}": cam_row(rot_deg=15, rot_detected=True, axis=(0, 0, 1) if i % 2 else (0, 0, -1),
                                    n_tracks=40 + 300 * i) for i in range(6)}
    d = decide(rotation_detected=True, axis_ok=True, net=15, cam=camera(rows))
    assert d.working_motion_model == "revolute" and d.physical_confidence == "HIGH"
    assert len(d.camera_evidence["consensus"]["rotating"]) == 6                  # sign-free axis match


def test_d18_camera_without_rotation_axis_can_confirm_translation():
    v = camera_vote(cam_row(rot_deg=0.2, null_deg=0.5, ub=8.0, trans=0.1, tnull=0.004), implied_min_rotation_deg=10)
    assert v["rotation"] == "ABSTAIN" and v["translation"] == "TRANSLATING"
    cc = camera_consensus({"cam_001": v})
    assert cc["translation"] == "TRANSLATION"


def test_d19_low_power_camera_abstains_and_casts_no_axis_vote():
    v = camera_vote(cam_row(rot_deg=1.5, rot_detected=False, null_deg=4.0, ub=6.0), implied_min_rotation_deg=5.0)
    assert v["rotation"] == "ABSTAIN" and v["axis"] is None
    few = camera_vote(cam_row(rot_deg=30, rot_detected=True, n_tracks=5))
    assert not few["reliable"] and few["rotation"] == "ABSTAIN"


def test_d20_noisy_depth_edge_outliers_are_downweighted_not_cut_by_displacement():
    """Robust interval evidence (RANSAC + Cauchy IRLS) on a slide whose moving tracks include 15 % wrong-surface depth
    samples in one camera: the per-camera evidence still reports no rotation and a translation, with no
    'displacement > travel' cut anywhere in the selector."""
    from estimotion_2part.joint_discovery.config import JointDiscoveryConfig
    from estimotion_2part.joint_discovery.model_selection import calibrated_noise
    from estimotion_2part.joint_discovery.motion_field import PointTable
    from estimotion_2part.joint_discovery.selection_admissibility import camera_motion_evidence
    from estimotion_2part.joint_discovery.support_consistency import candidate_independent_support
    from estimotion_2part.joint_discovery.synthetic import make_scene
    sc = make_scene("prismatic", seed=4, T=24, n_moving=150, wrong_surface_fraction={"cam_002": 0.15})
    noise = calibrated_noise(sc.obs, JointDiscoveryConfig())[0]
    tab = PointTable(sc.obs, noise, sc.calibs)
    sup = candidate_independent_support(sc.obs, noise)
    ev = camera_motion_evidence(tab, sup, [0, 4, 8, 12, 16, 20, 23], noise, sc.calibs, null_patches=12,
                                implied_min_rotation_deg=None)
    for cid, v in ev["votes"].items():
        assert v["rotation"] != "ROTATING", (cid, ev["per_camera"][cid]["rotation"])
    assert ev["consensus"]["translation"] == "TRANSLATION"
    src = Path(sa_mod.__file__).read_text()
    assert "drawer_travel" not in src and "displacement >" not in src


def test_d21_base_nudge_is_removed_from_camera_motion_and_tcp_geometry():
    from estimotion_2part.joint_discovery.config import JointDiscoveryConfig
    from estimotion_2part.joint_discovery.model_selection import calibrated_noise
    from estimotion_2part.joint_discovery.motion_field import PointTable
    from estimotion_2part.joint_discovery.selection_admissibility import base_frame_table
    from estimotion_2part.joint_discovery.support_consistency import candidate_independent_support
    from estimotion_2part.joint_discovery.synthetic import make_scene
    sc = make_scene("prismatic", seed=5, T=24, n_moving=150,
                    base_drift=dict(translation=[0.0, 0.012, 0.0], rotation_deg=1.0, axis=[0, 0, 1]))
    noise = calibrated_noise(sc.obs, JointDiscoveryConfig())[0]
    sup = candidate_independent_support(sc.obs, noise)
    assert sup["base_compensation"]["applied"]
    tab = PointTable(sc.obs, noise, sc.calibs)
    tb, info = base_frame_table(tab, sc.obs, sup["S_core"], sup["base_compensation"])
    assert info["frame"] == "BASE"
    S = sup["S_core"]
    T0, T1 = 0, sc.obs.frame_map.T - 1                                          # start vs end of the push
    d_w = np.linalg.norm(np.nanmedian(tab.X[T1, S] - tab.X[T0, S], axis=0))     # common motion of the base tracks
    d_b = np.linalg.norm(np.nanmedian(tb.X[T1, S] - tb.X[T0, S], axis=0))
    assert d_w > 0.008 and d_b < 0.15 * d_w, (d_w, d_b)                         # base tracks static in the base frame
    # TCP geometry in the same base frame: a straight stick path carried by a rotating base becomes straight again
    T = 12
    th = np.radians(np.linspace(0, 4, T))
    Tb = np.tile(np.eye(4), (T, 1, 1))
    Tb[:, 0, 0], Tb[:, 0, 1], Tb[:, 1, 0], Tb[:, 1, 1] = np.cos(th), -np.sin(th), np.sin(th), np.cos(th)
    p_base = np.c_[np.linspace(0, 0.1, T), np.full(T, 0.5), np.zeros(T)]
    W = np.einsum("nij,nj->ni", Tb[:, :3, :3], p_base)
    ev = contact_path_evidence([_stick_segment(range(T), sig=0.0003)], W, {}, base_T=Tb)
    assert ev["segments"][0]["line_rms_m"] < 1e-9 and ev["frame"] == "BASE"


def test_d22_braking_force_opposing_velocity_never_invalidates_the_slide():
    fs = force_support(dict(status="FORCE_NONDISCRIMINATIVE", force_vs_ee=dict(fraction_negative=0.9)))
    assert fs["per_candidate"] == dict(prismatic="NONDISCRIMINATIVE", revolute="NONDISCRIMINATIVE")
    d = decide(guide=True, force=dict(status="FAVOURS_REVOLUTE", reason="braking"))
    assert d.working_motion_model == "prismatic"                               # R excluded by rotation power
    assert all(h["check"] != "force_support" for k in KINDS for h in d.candidate_evidence[k]["hard_contradictions"])


def test_d23_force_agreeing_with_both_tangents_is_nondiscriminative():
    d = decide(implied=2.0, ub=1.5, mdr=1.2, ratio=5.0, fit_verdict="WEAK", force=dict(status="FORCE_NONDISCRIMINATIVE"))
    assert d.candidate_evidence["revolute"]["checks"]["force_support"]["verdict"] == "NONDISCRIMINATIVE"
    assert d.physical_confidence == "LOW"                                       # no forced R/P from force


def test_d24_force_unavailable_visual_choice_still_works():
    rows = {c: cam_row(rot_deg=20, rot_detected=True) for c in ("cam_001", "cam_002")}
    d = decide(rotation_detected=True, axis_ok=True, net=20, cam=camera(rows), force=None)
    assert d.working_motion_model == "revolute"
    assert d.candidate_evidence["revolute"]["checks"]["force_support"]["verdict"] == "UNAVAILABLE"


def test_d25_mismatched_rows_fail_explicitly():
    fm = FrameMap(np.arange(10), 2 * np.arange(10), np.arange(10) / 10.0, provenance="t")
    check_alignment(fm, F=np.zeros((10, 3)), p_tcp=np.zeros((10, 3)))
    with pytest.raises(ValueError, match="F has 9 rows"):
        check_alignment(fm, F=np.zeros((9, 3)))
    with pytest.raises(ValueError, match="not increasing"):
        check_alignment(FrameMap(np.arange(3), np.array([0, 2, 1]), np.arange(3) / 10.0, provenance="t"))
    with pytest.raises(ValueError, match="p_tcp has 30 rows"):
        check_alignment(fm, p_tcp=np.zeros((30, 3)))
    seg = contact_path_evidence([_stick_segment(range(25, 30))], np.zeros((10, 3)), {})   # rows beyond the TCP table
    assert seg["segments"][0]["status"] == "ABSTAIN" and "out of range" in seg["segments"][0]["reason"]


def test_d26_selector_has_no_torque_dynamics_or_simulator_dependencies():
    here = Path(sa_mod.__file__).resolve().parent
    banned_mod = ("sapien", "physx", "forceartgs_g9", "mujoco", "pinn", "torch")
    for name in ("physical_selection.py", "selection_admissibility.py", "force_guided_selection.py"):
        tree = ast.parse((here / name).read_text())
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module or "")
        assert not [m for m in mods if any(b in m.lower() for b in banned_mod)], (name, mods)
    fg = (here / "force_guided_selection.py").read_text()
    assert "wrench\"], float)[:, 0:3]" in fg and "[:, 3:6]" not in fg            # force columns only, never torque
    sel = (here / "selection_admissibility.py").read_text()
    for word in ("torque", "inertia", "damping", "friction"):
        assert f"{word}=" not in sel and f"{word}(" not in sel


# ================================================================================================ production invariants
def test_d32_fallback_is_never_certified():
    for kw in (dict(trans=0.001, tnull=0.004), dict(implied=2.0, ub=1.5, mdr=1.2, ratio=5.0, fit_verdict="WEAK"),
               storage_like()):
        d = decide(**kw)
        assert not d.physics_joint_export_ready and d.working_model_is_approximation
        assert d.physical_joint_status == "TYPE_UNOBSERVABLE"


def test_d34_same_evidence_gives_byte_identical_decisions():
    a = json.dumps(decide(**storage_like()).to_json(), sort_keys=True, default=str)
    b = json.dumps(decide(**storage_like()).to_json(), sort_keys=True, default=str)
    assert a == b


def test_leave_one_camera_out_flags_a_label_carried_by_one_camera():
    rows = {"cam_001": cam_row(rot_deg=20, rot_detected=True),
            "cam_002": cam_row(rot_deg=0.2, null_deg=0.3, ub=0.5, trans=0.1)}
    d = decide(cam=camera(rows, implied=20.0), implied=20.0, ub=25.0, mdr=1.0)
    assert set(d.camera_evidence["leave_one_camera_out"]) == {"cam_001", "cam_002"}
    if len(set(d.camera_evidence["leave_one_camera_out"].values()) | {d.working_motion_model}) > 1:
        assert "LOO_CAMERA_SENSITIVE" in d.failure_codes and d.physical_confidence != "HIGH"


def test_physical_decision_refuses_certified_approximation():
    with pytest.raises(ValueError):
        PhysicalDecision("IDENTIFIED_PRISMATIC", "prismatic", True, True, "prismatic", [], {}, {}, [])


def test_a_lone_rotating_camera_next_to_an_abstaining_one_is_not_cross_camera_agreement():
    """Black box (29/11): cam_001 9.0 deg vs its own null 8.25 deg, cam_002 below its null and without the power to
    exclude a hinge -> MINORITY_ROTATION: neither confirms nor denies (no P contradiction from one marginal camera)."""
    votes = dict(cam_001=camera_vote(cam_row(rot_deg=9.0, rot_detected=True, null_deg=8.25)),
                 cam_002=camera_vote(cam_row(rot_deg=3.3, null_deg=8.33, ub=6.2), implied_min_rotation_deg=10.0))
    assert votes["cam_002"]["rotation"] == "ABSTAIN"
    cc = camera_consensus(votes)
    assert cc["rotation"] == "MINORITY_ROTATION"
    rs = rotation_status(dict(rotation_detected=False), dict(axis_identifiable=False), dict(consensus=cc))
    assert rs["status"] == "NOT_DETECTED" and not rs["camera_confirmed"]
    both = camera_consensus(dict(votes, cam_002=camera_vote(cam_row(rot_deg=8.0, rot_detected=True, null_deg=2.0))))
    assert both["rotation"] == "ROTATION"
