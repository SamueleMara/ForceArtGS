"""Unified joint decision -- production wiring (FORCEARTGS_CODEX_UNIFIED_PHYSICAL_JOINT_DECISION section 10, D27-D35).

One synthetic end-to-end discovery run (``run_discovery`` -> ``run_selection_v2``, ~1 min) provides a real v2 directory
with the persisted camera / contact evidence bundle; B1 / B3 / offline are then run on it with the production code.
D31 reads the real 10-object offline sweep when ``FORCEARTGS_UNIFIED_SWEEP`` points at it (skipped otherwise).
"""
import json
import os
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from estimotion_2part.joint_discovery import force_guided_selection as fgs  # noqa: E402
from estimotion_2part.joint_discovery import selection_admissibility as sadm  # noqa: E402

KEYS = ("physical_joint_status", "working_motion_model", "physical_confidence", "decision_basis", "failure_codes",
        "rejected_candidates", "physics_joint_export_ready")


@pytest.fixture(scope="module")
def v2run(tmp_path_factory):
    from estimotion_2part.joint_discovery.cli import run_discovery
    from estimotion_2part.joint_discovery.config import JointDiscoveryConfig
    from estimotion_2part.joint_discovery.synthetic import make_scene
    c = JointDiscoveryConfig(mode="calibrated_joint_aware")
    c.fit.em_iterations, c.fit.n_seeds = 3, 3
    c.comparison.selection = "observable_physical_v2"
    c.comparison.uncertainty_method = "cluster_robust"
    c.comparison.remote_hinge_policy = "observability"
    c.selection_v2.null_patches = 12
    c.validate()
    sc = make_scene("prismatic", seed=11, T=24, n_moving=150)
    out = tmp_path_factory.mktemp("v2") / "r"
    run_discovery(sc.obs, sc.calibs, c, out, scene="synthetic")
    return out


def test_v2_writes_the_bundle_and_reports(v2run):
    for f in ("per_camera_motion.json", "contact_path_evidence.json", "bundle_manifest.json",
              "candidate_assessments.json", "selection_trace.json"):
        assert (v2run / "physical_evidence" / f).is_file(), f
    sel = json.loads((v2run / "joint_selection_v2.json").read_text())
    assert sel["working_motion_model"] in ("revolute", "prismatic")
    assert sel["physical_confidence"] in ("HIGH", "MODERATE", "LOW") and sel["decision_basis"]


def test_d27_b1_and_b3_load_the_new_evidence_no_default_none(v2run, tmp_path):
    sel = json.loads((v2run / "joint_selection_v2.json").read_text())
    b1 = fgs.reselect(v2run)
    b3 = fgs.reselect(v2run, force_guided=dict(status="FORCE_NONDISCRIMINATIVE"))
    assert b1["evidence_bundle"] == str(v2run / "physical_evidence") == b3["evidence_bundle"]
    assert b1["camera_evidence"]["consensus"] == json.loads(
        (v2run / "physical_evidence" / "per_camera_motion.json").read_text())["consensus"]
    for k in KEYS:
        assert b1[k] == sel[k], k                                              # v2 == B1 on identical evidence
    bare = tmp_path / "r"
    shutil.copytree(v2run, bare, ignore=shutil.ignore_patterns("physical_evidence"))
    with pytest.raises(FileNotFoundError, match="never silently defaults"):
        fgs.reselect(bare)
    assert fgs.reselect(bare, legacy_r_first=True)["working_motion_model"]      # historical control only
    src = Path(fgs.__file__).read_text()
    assert "B1 = reselect(v2, evidence_dir=bundle_dir)" in src
    assert "B3 = reselect(v2, force_guided=fg, evidence_dir=bundle_dir)" in src


def test_d28_authority_must_carry_the_selected_type(monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
    import joint_aware_reconstruction as jar
    calls = []

    class FakeAuth:
        def __init__(self, jt):
            self.joint_type = jt

    def fake_from_discovery(run, kind, scene, cams, decision_status, reference_time_index):
        calls.append(kind)
        return FakeAuth("revolute")                                           # wrong geometry for a prismatic label
    monkeypatch.setattr(jar, "authority_from_discovery", fake_from_discovery)
    monkeypatch.setattr(jar, "_decision", lambda run: "prismatic")
    r = types.SimpleNamespace(
        m=dict(multimodal=dict(accepted_dir="/nonexistent"), selection_v2=dict(
            physical_joint_status="TYPE_UNOBSERVABLE", working_motion_model="prismatic", reasons=["x"])),
        args=types.SimpleNamespace(selection="v2", declared_joint_type=None, working_branch_only=True,
                                   allow_inconsistent_diagnostics=False, cameras=["cam_001"]),
        scene=Path("/nonexistent"), branch=lambda k: Path("/nonexistent") / k, set=lambda *a, **k: None)
    with pytest.raises(jar.StageError, match="carries joint_type revolute"):
        jar.st_authority(r)
    assert calls == ["prismatic"]                                             # only the selected working branch


def test_d29_d30_cache_key_covers_code_config_and_inputs(v2run, tmp_path):
    key = fgs.cache_key(v2run, None, None, v2_dir=v2run)
    assert key["selector_code_sha256"] and key["selector_config_sha256"]
    old_style = {k: v for k, v in key.items() if not k.startswith("selector_")}
    assert old_style != key                                                   # a pre-patch v000 is never reused
    assert fgs.cache_key(v2run, None, dict(eps_v_mps=0.004), v2_dir=v2run) != key          # config edit
    copy = tmp_path / "r"
    shutil.copytree(v2run, copy)
    p = copy / "joint_candidates_v2.json"
    p.write_text(p.read_text() + " ")
    assert fgs.cache_key(copy, None, None, v2_dir=copy)["joint_candidates_v2"] != key["joint_candidates_v2"]
    pkg = tmp_path / "pkg"
    shutil.copytree(Path(sadm.__file__).parent, pkg, ignore=shutil.ignore_patterns("__pycache__"))
    h0 = sadm.selector_code_sha256(root=pkg)
    assert h0 == sadm.selector_code_sha256()
    (pkg / "physical_selection.py").write_text((pkg / "physical_selection.py").read_text() + "\n# edit\n")
    assert sadm.selector_code_sha256(root=pkg) != h0                         # an edited selector file invalidates


def test_d30_live_controller_does_not_reuse_a_stale_version(v2run, tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
    import joint_aware_reconstruction as jar
    root = tmp_path / "job"
    v0 = root / "joint_selection_force_guided" / "v000"
    v0.mkdir(parents=True)
    (v0 / "selection_force_guided.json").write_text("{}")
    want = fgs.cache_key(v2run, None)
    (v0 / "source_hashes.json").write_text(json.dumps({k: v for k, v in want.items() if not k.startswith("selector_")}))
    ran = []

    def fake_run(scene, acc, out, robot_archive=None, log=print):
        ran.append(Path(out).name)
        return dict(out_dir=str(out), B0="", B1="", B3="", force_evidence_status=None,
                    force_changed_decision_beyond_B1=False)
    monkeypatch.setattr(fgs, "run", fake_run)
    monkeypatch.setattr(fgs, "cache_key", lambda acc, arc=None, config=None, v2_dir=None: want)
    acc = tmp_path / "acc"
    acc.mkdir()
    r = types.SimpleNamespace(m=dict(multimodal=dict(accepted_dir=str(acc)), discovery={}),
                              args=types.SimpleNamespace(robot_archive=None), root=root, scene=Path("/x"))
    p = jar.force_guided_selection(r)
    assert ran == ["v001"] and p.parent.name == "v001"


def test_d33_no_heldout_frame_enters_the_camera_evidence(v2run):
    part = json.loads((v2run / "model_comparison" / "block_partition.json").read_text())
    held = {t for b, h in zip(part["blocks"], part["heldout"]) if h for t in b}
    man = json.loads((v2run / "physical_evidence" / "bundle_manifest.json").read_text())
    assert not set(man["provenance"]["boundaries"]) & held


def test_d34_d35_offline_equals_live_and_is_deterministic(v2run, tmp_path):
    st1 = fgs.run("synthetic", v2run, tmp_path / "live", v2_dir=v2run, log=lambda *a: None)
    st2 = fgs.run("synthetic", v2run, tmp_path / "offline", v2_dir=v2run, log=lambda *a: None)
    a = json.loads((tmp_path / "live" / "selection_force_guided.json").read_text())
    b = json.loads((tmp_path / "offline" / "selection_force_guided.json").read_text())
    for k in KEYS:
        assert a[k] == b[k], k
    assert st1["B3"] == st2["B3"]
    direct = fgs.reselect(v2run, force_guided=dict(status="FORCE_UNAVAILABLE", reason=a["force_guided"]["reason"]))
    assert direct["working_motion_model"] == a["working_motion_model"]
    ta = (tmp_path / "live" / "selection_trace.json").read_text()
    tb = (tmp_path / "offline" / "selection_trace.json").read_text()
    assert ta == tb                                                           # byte-identical trace


@pytest.mark.skipif(not os.environ.get("FORCEARTGS_UNIFIED_SWEEP"), reason="set FORCEARTGS_UNIFIED_SWEEP=<sweep dir>")
def test_d31_real_offline_sweep_one_working_type_each_and_consistent_authority():
    d = Path(os.environ["FORCEARTGS_UNIFIED_SWEEP"])
    cov = json.loads((d / "coverage_summary.json").read_text())
    assert cov["n_pipeline_error"] == 0 and cov["n_decided"] == cov["n_found"]
    assert cov["all_v2_eq_b3_eq_authority"]
    meta = json.loads((d / "RUN_METADATA.json").read_text())
    assert "no AllTracker, 3DGS, dynamics or PhysX" in meta["inputs"]
    for obj in (d / "per_object").iterdir():
        dec = json.loads((obj / "decision.json").read_text())
        assert dec["working_motion_model"] in ("revolute", "prismatic")
        rep = json.loads((obj / "replay_integration_check.json").read_text())
        assert rep["types_match"], obj.name
