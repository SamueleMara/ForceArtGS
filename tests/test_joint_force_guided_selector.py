"""Repaired candidate-wise selector (spec tests 9-13, 15, 17): an R failure fails THAT revolute geometry, the slide is
evaluated on the same evidence, and certification / export gates are unchanged."""
import inspect

from estimotion_2part.joint_discovery import force_guided_selection as FG
from estimotion_2part.joint_discovery.physical_selection import select_physical_joint

from force_guided_fixtures import selector_inputs


def sel(force=None, legacy=False, **kw):
    ev = selector_inputs(**kw)
    rob = dict(contact=dict(status="ABSTAIN"), force=dict(status="ABSTAIN"))
    if force is not None:
        rob["force_guided"] = force
    return select_physical_joint(**ev, robot_evidence=rob, legacy_r_first=legacy)


def test_T10_remote_hinge_selects_a_prismatic_working_model_instead_of_model_inconsistent():
    old, new = sel(legacy=True), sel()
    assert (old.physical_joint_status, old.working_motion_model) == ("MODEL_INCONSISTENT", "none")
    assert (new.physical_joint_status, new.working_motion_model) == ("TYPE_UNOBSERVABLE", "prismatic")
    # fitted hinge 6.8 half-diagonals off a reliable interface; the pooled 46.9 deg does not close the measured travel
    # about it (kinematically inconsistent, discounted): R contradicted, the slide is not -> tier 1 prismatic
    assert "HINGE_ASSEMBLY_CONTRADICTED" in new.failure_codes and new.selected_candidate is None
    assert new.decision_basis.startswith("TIER 1") and "CAMERA_ROTATION_KINEMATICALLY_INCONSISTENT" in new.failure_codes
    # the same rotation, if it DID close about the hinge, would contradict the slide too -> tier 5, both reported
    both = sel(closure="PASS")
    assert both.decision_basis.startswith("TIER 5") and set(both.rejected_candidates) == {"revolute", "prismatic"}


def test_T11_each_R_failure_fails_only_the_revolute_candidate():
    hinge = sel()
    axis = sel(hinge_fit="PLAUSIBLE", hinge_field="PLAUSIBLE", d10_fit=0.05, axis_dis=True, closure="PASS")
    pred = sel(hinge_fit="PLAUSIBLE", hinge_field="PLAUSIBLE", d10_fit=0.05, ho_pref="prismatic", closure="PASS")
    # unified decision: an assembly contradiction is decisive (independent geometry); a fitted-axis mismatch or an
    # indistinguishable held-out preference is weak evidence and cannot overturn the measured rotation
    assert "HINGE_ASSEMBLY_CONTRADICTED" in hinge.rejected_candidates["revolute"]
    assert hinge.working_motion_model == "prismatic" and hinge.physical_joint_status == "TYPE_UNOBSERVABLE"
    assert any(w["code"] == "FIT_FIELD_AXIS_DISAGREE"
               for w in axis.candidate_evidence["revolute"]["weak_evidence"])
    assert axis.working_motion_model == "revolute" and axis.physical_joint_status == "TYPE_UNOBSERVABLE"
    assert pred.candidate_evidence["prismatic"]["checks"]["heldout_rgbd"]["verdict"] == "ABSTAIN"
    assert pred.working_motion_model == "revolute"
    for d in (hinge, axis, pred):
        assert "revolute" in d.candidate_evidence and "prismatic" in d.candidate_evidence
    for kw in (dict(), dict(hinge_fit="PLAUSIBLE", hinge_field="PLAUSIBLE", d10_fit=0.05, axis_dis=True),
               dict(hinge_fit="PLAUSIBLE", hinge_field="PLAUSIBLE", d10_fit=0.05, ho_pref="prismatic")):
        assert sel(legacy=True, **kw).physical_joint_status == "MODEL_INCONSISTENT"        # the old early returns


def test_T12_genuine_rotation_with_a_plausible_hinge_stays_revolute_and_force_cannot_flip_it():
    d = sel(hinge_fit="PLAUSIBLE", hinge_field="PLAUSIBLE", d10_fit=0.05, ho_pref="revolute", sep="SEPARABLE",
            closure="PASS")
    assert d.physical_joint_status == "IDENTIFIED_REVOLUTE"
    f = sel(hinge_fit="PLAUSIBLE", hinge_field="PLAUSIBLE", d10_fit=0.05, ho_pref="revolute", sep="SEPARABLE",
            closure="PASS", force=dict(status="FAVOURS_PRISMATIC"))
    assert f.physical_joint_status == "IDENTIFIED_REVOLUTE" and "FORCE_DISAGREES" in f.failure_codes
    assert f.physics_joint_export_ready is False


def test_T13_neither_model_explains_the_motion_keeps_model_inconsistent_with_reasons():
    def sel_old(force=None, **kw):
        ev = selector_inputs(**kw)
        rob = dict(contact=dict(status="ABSTAIN"), force=dict(status="ABSTAIN"))
        if force is not None:
            rob["force_guided"] = force
        return select_physical_joint(**ev, robot_evidence=rob, cfg=dict(always_select_joint_type=False))
    a = sel_old(sep="SEPARABLE", ho_pref="revolute")                   # real rotation, R better, but impossible hinge
    b = sel_old(inconsistent=True)                                     # two rigid groups
    for d in (a, b):
        assert d.physical_joint_status == "MODEL_INCONSISTENT" and d.working_motion_model == "none" and d.reasons
    assert "ROTATION_INCOMPATIBLE_WITH_SLIDE" in a.failure_codes
    c = sel_old(force=dict(status="FAVOURS_REVOLUTE"))                 # force favours a geometrically failed R
    assert c.physical_joint_status == "MODEL_INCONSISTENT"


def test_T13b_default_always_delivers_revolute_or_prismatic_with_the_diagnosis_kept():
    # a rotation that closes about the (contradicted) hinge rejects both candidates
    a = sel(sep="SEPARABLE", ho_pref="revolute", closure="PASS")
    b = sel(inconsistent=True, closure="PASS")
    c = sel(force=dict(status="FAVOURS_REVOLUTE"), closure="PASS")
    for d, diag in ((a, "MODEL_INCONSISTENT"), (b, "SUPPORT_INCONSISTENT"), (c, "MODEL_INCONSISTENT")):
        assert d.working_motion_model in ("revolute", "prismatic") and d.physical_joint_status == "TYPE_UNOBSERVABLE"
        assert d.underlying_diagnosis == diag and d.physics_joint_export_ready is False
        assert d.physical_confidence == "LOW" and set(d.rejected_candidates) == {"revolute", "prismatic"}
    assert a.working_motion_model == "revolute"                        # tier 5: separable held-out blocks prefer R
    assert c.working_motion_model == "prismatic"                       # force never resurrects a contradicted R
    assert "SUPPORT_INCONSISTENT" in b.failure_codes


def test_T15_no_declaration_input_anywhere_in_the_automatic_path():
    for fn in (select_physical_joint, FG.run, FG.reselect, FG.force_guided_evidence):
        assert not any("declar" in p for p in inspect.signature(fn).parameters)


def test_T17_working_branch_never_bypasses_the_export_gate():
    d = sel()
    assert d.physical_joint_status == "TYPE_UNOBSERVABLE" and d.physics_joint_export_ready is False
    assert d.working_model_is_approximation is True and d.selected_candidate is None


def test_no_half_diagonal_cutoff_a_hinge_off_the_interface_is_contradicted_at_any_ratio():
    # closure spec: the 10-half-diagonal REMOTE threshold is gone; 5-7x (dog / robot dog) is as contradicted as 37x
    for d10, half in ((23.95, 0.64), (2.3, 0.34), (1.89, 0.36)):
        d = sel(d10_fit=d10, half=half)
        assert "HINGE_ASSEMBLY_CONTRADICTED" in d.rejected_candidates["revolute"], (d10, half)
        assert "REMOTE_HINGE_DEGENERACY" not in d.failure_codes and d.working_motion_model == "prismatic"


def test_T14_force_unavailable_leaves_the_visual_decision_intact():
    a, b = sel(), sel(force=dict(status="FORCE_UNAVAILABLE"))
    assert (a.physical_joint_status, a.working_motion_model) == (b.physical_joint_status, b.working_motion_model)
