"""Offline re-selection of every saved object run with the PRODUCTION decision path (unified joint decision spec,
section 9). Read-only on the results tree; append-only output root.

For each ``<results>/forceartgs_joint_aware/*_full`` with a cached multimodal accepted state it runs exactly what the
controller runs at the select stage -- ``force_guided_selection.run`` (B0 historical control, B1 = repaired v2 on the
camera / contact evidence bundle, B3 = B1 evidence + 3D force direction) -- and then the controller's own
``integration_contract.authority_from_discovery`` for the selected working type, checking the authority's joint type.
No AllTracker, no 3DGS, no dynamics, no PhysX: only cached tracks, support, folds, candidates, contact and force.

    python -m estimotion_2part.joint_discovery.offline_reselect --results <results_dd_mm_yy> --out <new dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def discover_runs(results_root) -> list:
    root = Path(results_root)
    ja = root / "forceartgs_joint_aware" if (root / "forceartgs_joint_aware").is_dir() else root
    runs = []
    for d in sorted(ja.glob("*_full")):
        if (d / "multimodal_refine" / "accepted" / "selection" / "joint_selection_v2.json").is_file() and \
                (d / "run_manifest.json").is_file():
            runs.append(d)
    return runs


def _json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else None


def original_decisions(run: Path) -> dict:
    acc = run / "multimodal_refine" / "accepted"
    v2 = _json(acc / "selection" / "joint_selection_v2.json") or {}
    sel = _json(run / "selection.json") or {}
    fgs = sorted((run / "joint_selection_force_guided").glob("v[0-9][0-9][0-9]"))
    b3 = _json(fgs[-1] / "STATUS.json") if fgs else None
    return dict(v2=f"{v2.get('physical_joint_status')}/{v2.get('working_motion_model')}",
                b3=None if b3 is None else b3.get("B3"),
                final_selection=f"{sel.get('status')}/{sel.get('working_motion_model') or sel.get('selected')}"
                if sel else None, b3_version=None if not fgs else fgs[-1].name)


def reselect_one(run: Path, out: Path, log=print) -> dict:
    from .force_guided_selection import run as fg_run
    from .integration_contract import AuthorityError, authority_from_discovery
    man = json.loads((run / "run_manifest.json").read_text())
    scene = Path(man["scene"])
    acc = run / "multimodal_refine" / "accepted"
    arc = (man.get("discovery") or {}).get("robot_archive")
    arc = arc if arc and Path(arc).is_file() else None
    t0 = time.time()
    st = fg_run(scene, acc, out / "selection", robot_archive=arc, log=log)
    sel_dir = out / "selection"
    B1 = json.loads((sel_dir / "selection_corrected_visual.json").read_text())
    B3 = json.loads((sel_dir / "selection_force_guided.json").read_text())
    wk = B3["working_motion_model"]
    if wk not in ("revolute", "prismatic"):
        raise AssertionError(f"working model {wk!r}: the unified decision must deliver revolute or prismatic")
    # final JointAuthority with the controller's own builder (working-branch-only hand-off)
    try:
        status = "identified" if B3["physical_joint_status"].startswith("IDENTIFIED_") else "ambiguous"
        auth = authority_from_discovery(acc, wk, scene, man.get("cameras"), decision_status=status,
                                        reference_time_index=0)
        auth_rep = dict(status="OK", joint_type=auth.joint_type, axis_world=np.asarray(auth.axis_world).tolist(),
                        origin_world=None if auth.origin_world is None else np.asarray(auth.origin_world).tolist(),
                        q_span=float(np.ptp(auth.q)), q_units=auth.q_units, T=int(auth.T))
    except AuthorityError as e:
        auth_rep = dict(status="AUTHORITY_ERROR", reason=str(e), joint_type=None)
    cj = json.loads((acc / "selection" / "joint_candidates_v2.json").read_text())["candidates"]
    cand_axis = cj.get(wk, {}).get("axis")
    rep = dict(selected_working_type=wk, authority_joint_type=auth_rep.get("joint_type"),
               types_match=auth_rep.get("joint_type") == wk, v2_equals_b3=B1["working_motion_model"] == wk,
               authority=auth_rep, selected_candidate_axis_v2=cand_axis,
               note="authority built by integration_contract.authority_from_discovery (controller code) from the "
                    "accepted multimodal state, all-frame refit of the selected candidate kind")
    (out / "replay_integration_check.json").write_text(json.dumps(rep, indent=1, default=str))
    ev = B3.get("evidence_bundle") or st.get("evidence_bundle")
    for f in ("per_camera_motion.json", "kinematic_closure_per_camera.csv"):
        src = Path(ev) / f if ev else None
        if src is not None and src.is_file():
            (out / f).write_text(src.read_text())
    for f in ("candidate_assessments.json", "selection_trace.json"):
        if (sel_dir / f).is_file():
            (out / f).write_text((sel_dir / f).read_text())
    dec = {k: B3.get(k) for k in ("physical_joint_status", "working_motion_model", "working_model_is_approximation",
                                  "physics_joint_export_ready", "selected_candidate", "physical_confidence",
                                  "decision_basis", "underlying_diagnosis", "failure_codes", "rejected_candidates",
                                  "decision_path", "force_evidence_status")}
    (out / "decision.json").write_text(json.dumps(dict(dec, B1=f"{B1['physical_joint_status']}/{B1['working_motion_model']}"),
                                                  indent=1, default=str))
    comp = physical_comparison(out, ev, dec)
    return dict(status=st, B1=B1, B3=B3, authority=rep, runtime_s=round(time.time() - t0, 1), comparison=comp)


def physical_comparison(out: Path, ev_dir, dec) -> dict:
    """candidate_physical_comparison.json: both candidates' checks, the fitted hinge vs the observed interface, and per
    camera the claimed rotation vs the measured travel with the rigid-motion closure verdicts."""
    cam = _json(Path(ev_dir) / "per_camera_motion.json") if ev_dir else None
    kc = _json(Path(ev_dir) / "kinematic_closure.json") if ev_dir else None
    ca = _json(out / "candidate_assessments.json") or {}
    per = {}
    for cid, row in ((cam or {}).get("per_camera") or {}).items():
        rows = [r for r in (kc or {}).get("rows", []) if r.get("group") == cid and r.get("split") == "train"]
        rad = [r["hinge_radial_distance_median_m"] for r in rows if r.get("hinge_radial_distance_median_m") is not None]
        r_m = float(np.median(rad)) if rad else None
        rot, tr = row.get("rotation") or {}, row.get("translation") or {}
        th, d = rot.get("net_deg"), tr.get("norm_m")
        cl = row.get("closure") or {}
        per[cid] = dict(
            claimed_net_rotation_deg=th, rotation_ci95_deg=rot.get("ci95_deg"), rotation_null_q95_deg=rot.get("null_q95_deg"),
            axis_identifiable=rot.get("axis_identifiable"), measured_net_travel_m=d,
            travel_null_q95_m=tr.get("null_q95_m"), straightness=tr.get("straightness"),
            fitted_hinge_radial_distance_median_m=r_m,
            travel_predicted_by_claimed_angle_about_fitted_hinge_m=None if (r_m is None or th is None) else
            float(2 * r_m * abs(np.sin(np.radians(th) / 2))),
            angle_compatible_with_travel_about_fitted_hinge_deg=None if (r_m is None or d is None) else
            float(np.degrees(2 * np.arcsin(min(1.0, d / (2 * max(r_m, 1e-9)))))),
            vote=dict(rotation=(row.get("vote") or {}).get("rotation"),
                      reason=(row.get("vote") or {}).get("rotation_reason"),
                      translation=(row.get("vote") or {}).get("translation")),
            closure={k: (None if not isinstance(v, dict) else {x: v.get(x) for x in (
                "verdict", "reason", "inconsistent_share", "consistent_share", "median_rho", "max_rho", "n_intervals",
                "preference", "sum_delta", "ci95") if x in v}) for k, v in cl.items()
                     if k not in ("paired_heldout", "n_valid_intervals")},
            paired_heldout=cl.get("paired_heldout"))
    comp = dict(scene_decision=dec, per_camera=per,
                candidates={k: dict(checks={n: v.get("verdict") for n, v in (a.get("checks") or {}).items()},
                                    hard=[h["code"] for h in a.get("hard_contradictions", [])],
                                    weak=[h["code"] for h in a.get("weak_evidence", [])],
                                    positive=[h["check"] for h in a.get("positive_evidence", [])],
                                    reasons={n: v.get("reason") for n, v in (a.get("checks") or {}).items()})
                            for k, a in ca.items()},
                hinge_vs_interface=((ca.get("revolute") or {}).get("measurements") or {}).get("hinge"),
                closure_candidates=(kc or {}).get("candidates"), closure_pooled=(kc or {}).get("pooled"),
                closure_rule=(kc or {}).get("rule"), frame=(kc or {}).get("frame"))
    (out / "candidate_physical_comparison.json").write_text(json.dumps(comp, indent=1, default=str))
    return comp


_VOTE = {"ROTATING": "R", "NOT_ROTATING": "noR", "INCONSISTENT_ROTATION": "incR", "ABSTAIN": "abst"}


def _f(x, nd=3):
    try:
        return f"{float(x):.{nd}g}"
    except (TypeError, ValueError):
        return "-"


def _cam_summary(out: Path) -> str:
    p = out / "per_camera_motion.json"
    if not p.is_file():
        return ""
    cm = json.loads(p.read_text())
    parts = []
    for cid, v in (cm.get("votes") or {}).items():
        parts.append(f"{cid}:{'R' if v['rotation'] == 'ROTATING' else 'noR' if v['rotation'] == 'NOT_ROTATING' else 'incR' if v['rotation'] == 'INCONSISTENT_ROTATION' else '-'}"
                     f"/{'T' if v['translation'] == 'TRANSLATING' else '-'}" + ("" if v.get("reliable") else "(unrel)"))
    return " ".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, type=Path, help="results_<dd_mm_yy> root (read-only)")
    ap.add_argument("--out", required=True, type=Path, help="NEW output root (append-only; must not exist)")
    ap.add_argument("--scenes", nargs="*", default=None, help="substring filter on the scene name")
    ap.add_argument("--before", type=Path, default=None, help="a previous offline sweep (read-only) for the before/after "
                                                              "table")
    ap.add_argument("--expect", nargs="*", default=None, help="scene substrings that must be present; a missing one is "
                                                              "counted as MISSING, never as a pass")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refusing to write into existing {a.out} (append-only)")
    runs = discover_runs(a.results)
    if a.scenes:
        runs = [r for r in runs if any(s in r.name for s in a.scenes)]
    a.out.mkdir(parents=True)
    from .selection_admissibility import selector_code_sha256
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parents[2]).stdout.strip()
    except OSError:
        git = None
    meta = dict(created=time.strftime("%F %T"), results_root=str(a.results), n_runs_found=len(runs),
                runs=[r.name for r in runs], selector_code_sha256=selector_code_sha256(), git_head=git,
                python=sys.executable, platform=platform.platform(),
                inputs="cached tracks / support / folds / candidates / contact / 3D force only; no AllTracker, 3DGS, "
                       "dynamics or PhysX")
    (a.out / "RUN_METADATA.json").write_text(json.dumps(meta, indent=1))
    rows, failures = [], []
    for run in runs:
        scene = run.name.split("_multiview")[0]
        out = a.out / "per_object" / scene
        out.mkdir(parents=True)
        orig = original_decisions(run)
        print(f"== {scene}", flush=True)
        try:
            r = reselect_one(run, out)
        except Exception as e:                                   # recorded honestly, the sweep continues
            failures.append(dict(scene=scene, status="PIPELINE_ERROR", error=f"{type(e).__name__}: {e}",
                                 traceback=traceback.format_exc()))
            rows.append(dict(scene=scene, original_v2=orig["v2"], original_b3=orig["b3"],
                             original_final=orig["final_selection"], repaired_v2=None, repaired_b3=None,
                             working=None, status="PIPELINE_ERROR", error=f"{type(e).__name__}: {e}"))
            print(f"   PIPELINE_ERROR {type(e).__name__}: {e}", flush=True)
            continue
        B1, B3, au = r["B1"], r["B3"], r["authority"]
        old_wk = (orig["final_selection"] or "/").split("/")[-1]
        before = _json(a.before / "per_object" / scene / "decision.json") if a.before else None
        hm = (r.get("comparison") or {}).get("hinge_vs_interface") or {}
        pcs = (r.get("comparison") or {}).get("per_camera") or {}
        clos = " ".join(f"{c}:{_VOTE.get((v.get('vote') or {}).get('rotation'), '-')}"
                        f"[intervals {(v.get('closure') or {}).get('camera_rotation', {}).get('verdict', '-')}]"
                        f"({_f(v.get('claimed_net_rotation_deg'))}deg/{_f(v.get('measured_net_travel_m'))}m"
                        f"->{_f(v.get('angle_compatible_with_travel_about_fitted_hinge_deg'))}deg)"
                        for c, v in pcs.items())
        paired = " ".join(f"{c}:{((v.get('paired_heldout') or {}).get('R_FIT_vs_P_FIT') or {}).get('preference') or 'none'}"
                          for c, v in pcs.items())
        row = dict(scene=scene, original_v2=orig["v2"], original_b3=orig["b3"], original_final=orig["final_selection"],
                   repaired_v2=f"{B1['physical_joint_status']}/{B1['working_motion_model']}",
                   repaired_b3=f"{B3['physical_joint_status']}/{B3['working_motion_model']}",
                   working=B3["working_motion_model"], status=B3["physical_joint_status"],
                   confidence=B3.get("physical_confidence"), export_ready=B3["physics_joint_export_ready"],
                   underlying_diagnosis=B3.get("underlying_diagnosis"),
                   authority_type=au.get("authority_joint_type"), v2_eq_b3_eq_authority=bool(
                       au["types_match"] and au["v2_equals_b3"]),
                   changed_vs_original=old_wk != B3["working_motion_model"],
                   before_sweep=None if before is None else
                   f"{before.get('physical_joint_status')}/{before.get('working_motion_model')} "
                   f"({before.get('physical_confidence')})",
                   hinge_d10_m=hm.get("fit_d10_to_interface_m"), hinge_ratio=hm.get("ratio_to_half_diag"),
                   hinge_verdict=hm.get("fit_verdict"), refit=(hm.get("restricted_refit") or {}).get("supported"),
                   camera_closure=clos, paired_heldout_R_vs_P=paired,
                   hard=json.dumps({k: v.get("hard") for k, v in ((r.get("comparison") or {}).get("candidates") or {}).items()}),
                   force=B3.get("force_evidence_status"), cameras=_cam_summary(out),
                   rejected=json.dumps(B3.get("rejected_candidates") or {}),
                   basis=B3.get("decision_basis"), runtime_s=r["runtime_s"])
        rows.append(row)
        if B3["physical_joint_status"] == "TYPE_UNOBSERVABLE" or "FALLBACK_NO_IDENTIFIABLE_MOTION" in (B3.get("failure_codes") or []):
            failures.append(dict(scene=scene, status="LOW_IDENTIFICATION", working=row["working"],
                                 confidence=row["confidence"], codes=B3.get("failure_codes"), basis=row["basis"]))
        print(f"   {row['repaired_b3']} ({row['confidence']}) authority {row['authority_type']} | {row['basis'][:140]}",
              flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out / "sweep_decisions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    L = ["# Unified joint decision -- offline sweep", "", f"results: `{a.results}`  ", f"selector code sha256: "
         f"`{meta['selector_code_sha256'][:16]}`  git: `{git}`", "",
         "| scene | original final | before (previous sweep) | patched v2 | patched B3 | confidence | export | "
         "authority | v2=B3=auth | fitted hinge to interface | camera rotation vote [per-interval closure] (claimed / "
         "travel -> angle the fitted hinge allows) | paired held-out | hard contradictions | basis |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['scene']} | {r.get('original_final')} | {r.get('before_sweep')} | {r.get('repaired_v2')} | "
                 f"{r.get('repaired_b3')} | {r.get('confidence')} | {r.get('export_ready')} | {r.get('authority_type')} | "
                 f"{r.get('v2_eq_b3_eq_authority')} | {_f(r.get('hinge_d10_m'))} m ({_f(r.get('hinge_ratio'))} x, "
                 f"{r.get('hinge_verdict')}; refit {r.get('refit')}) | {r.get('camera_closure')} | "
                 f"{r.get('paired_heldout_R_vs_P')} | {r.get('hard')} | {(r.get('basis') or r.get('error') or '')[:160]} |")
    (a.out / "sweep_decisions.md").write_text("\n".join(L) + "\n")
    ok = [r for r in rows if r.get("working") in ("revolute", "prismatic")]
    (a.out / "coverage_summary.json").write_text(json.dumps(dict(
        n_found=len(runs), n_decided=len(ok), n_pipeline_error=len(rows) - len(ok),
        working=dict(revolute=sum(r["working"] == "revolute" for r in ok),
                     prismatic=sum(r["working"] == "prismatic" for r in ok)),
        identified=sum(str(r.get("status", "")).startswith("IDENTIFIED_") for r in ok),
        all_v2_eq_b3_eq_authority=all(r["v2_eq_b3_eq_authority"] for r in ok),
        changed=[r["scene"] for r in ok if r["changed_vs_original"]],
        missing_expected=[e for e in (a.expect or []) if not any(e in r.name for r in runs)]), indent=1))
    (a.out / "failures_and_abstentions.json").write_text(json.dumps(failures, indent=1, default=str))
    print(f"done: {a.out / 'sweep_decisions.md'}")
    return 0 if len(ok) == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
