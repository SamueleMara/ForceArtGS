#!/usr/bin/env python
"""Executed regression of the revolute 2 pi branch fix (spec FORCEARTGS_CODEX_DEFINITIVE_REVOLUTE_2PI_BRANCH_FIX.md, 8-9).

Runs the SAME inputs through the pre-fix joint_discovery package (``--baseline-commit``, default 3f93fec: the last
commit before the fix; extracted read-only with ``git archive``) and through the working tree, and writes:

  baseline_vs_fixed.csv    per frame: q_raw (HEAD), q_corrected, integer turns k, q_valid, q_sigma, frame kind,
                           qdot / qddot, prior residual (HEAD Euclidean vs fixed circular)
  fit_summary.csv          per case: seed, LS cost and temporal-prior cost (HEAD vs fixed), max |dq|, axis / hinge
                           change, covariance status, re-solves, winding flags, q error vs GT (synthetic)
  downstream_summary.csv   authority / extension re-runs on cached real data; PhysX replay NOT_RUN (stated)
  <case>_q_comparison.png  raw vs fixed q and (separately) qdot, observed vs interpolated frames marked
  branch_contract.json     algorithm version + contract hash (cache key of every q-dependent output)

Cases (any scene, real or simulated; no AllTracker / 3DGS rerun): the final fit ``fit_joint_hypotheses`` from each
cached run's own tracks_observations.npz, reference time and configuration, plus the authority / frozen-extension
re-run. Runs come from ``--runs <job dir> ...`` and/or every ``*_joint_aware_full`` job under
``--results-root/forceartgs_joint_aware`` (narrowed by ``--scenes``). ``--synthetic`` adds two generated scenes with a
2 pi spike injected into the initial q.

  python tools/revolute_branch_regression.py --out "<SSD>/results_<dd_mm_yy>/revolute_branch_fix" \
      --results-root "<SSD>/results_28_11_26"
"""
from __future__ import annotations

import argparse
import csv
import importlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from estimotion_2part.joint_discovery import angle_branch as ab  # noqa: E402

TP = 2 * np.pi


def head_package(tmp: Path, commit="HEAD"):
    """The committed joint_discovery package as module ``jd_head`` (read-only ``git archive``; the repo is untouched)."""
    blob = subprocess.run(["git", "-C", str(ROOT), "archive", commit, "estimotion_2part/joint_discovery"],
                          capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
        tf.extractall(tmp)
    pkg = tmp / "head_pkg"
    pkg.mkdir()
    (tmp / "estimotion_2part" / "joint_discovery").rename(pkg / "jd_head")
    sys.path.insert(0, str(pkg))
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", commit], capture_output=True, text=True).stdout.strip()
    return sha


def _mod(pkg, name):
    return importlib.import_module(f"{pkg}.{name}")


def prior_cost(q, ts, sigma, loss, f_scale, kind):
    import torch
    from estimotion_2part.joint_discovery.torch_lsq import RobustLoss
    r = ab.temporal_prior_residuals(q, ts, sigma, kind=kind)
    return RobustLoss(loss, f_scale).cost(torch.as_tensor(r))


def rates(q, ts):
    qd = np.gradient(q, ts)
    return qd, np.gradient(qd, ts)


# --------------------------------------------------------------------------- synthetic stand-ins
PATTERNS = {
    # the reported trajectories have an isolated +2 pi (fridge) / -2 pi (washer) sample next to valid neighbours
    "synthetic_fridge_pattern": dict(seed=101, max_angle_deg=75.0, spike=(2, +1)),
    "synthetic_washer_pattern": dict(seed=102, max_angle_deg=40.0, spike=(3, -1)),
}


def synthetic_case(name, spec, rows, frames, plots):
    from estimotion_2part.joint_discovery.config import JointDiscoveryConfig
    from estimotion_2part.joint_discovery.synthetic import make_scene
    out = {}
    sc = make_scene("revolute", seed=spec["seed"], T=24, max_angle_deg=spec["max_angle_deg"], dropout=0.05)
    T = sc.obs.frame_map.T
    ts = sc.obs.frame_map.timestamp_s
    for t in (9, 10):                                    # two frames without any visual row (in-solver interpolation)
        sc.obs.uv_valid[sc.obs.time == t] = False
    ref = 0
    q_gt = sc.gt_q - sc.gt_q[ref]
    seed_q = q_gt.copy()
    i, k = spec["spike"]
    seed_q[i] += k * TP
    cfg = JointDiscoveryConfig(mode="calibrated_joint_aware").validate()
    for lab, pkg in (("HEAD", "jd_head"), ("FIXED", "estimotion_2part.joint_discovery")):
        GF = _mod(pkg, "geometry_fit")
        Seed = _mod(pkg, "candidates").Seed
        P = GF.Problem(sc.obs, sc.calibs, cfg, ref=ref, use_depth=True)
        t0 = time.time()
        c, nll = GF.fit_hypothesis(P, Seed("revolute", sc.gt_axis, sc.gt_origin, seed_q, np.ones(T, bool), {}))
        out[lab] = dict(c=c, nll=nll, s=time.time() - t0)
    _emit(name, "SYNTHETIC (2 pi spike injected into the initial q)", out, ts, cfg,
          rows, frames, plots, q_gt=q_gt, axis_gt=sc.gt_axis, seed_note=f"initial q[{i}] += {k:+d} x 2 pi")


def _axis_angle_deg(a, b):
    return float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b))))))


def _line_dist(a1, o1, a2, o2):
    if o1 is None or o2 is None:
        return None
    n = np.cross(a1, a2)
    if np.linalg.norm(n) < 1e-9:
        d = np.asarray(o2) - np.asarray(o1)
        return float(np.linalg.norm(d - (d @ a1) * a1))
    return float(abs((np.asarray(o2) - np.asarray(o1)) @ n) / np.linalg.norm(n))


def _emit(name, provenance, out, ts, cfg, rows, frames, plots, q_gt=None, axis_gt=None, seed_note=""):
    h, f = out["HEAD"]["c"], out["FIXED"]["c"]
    sig = cfg.fit.temporal_sigma_qacc
    loss, fs = cfg.fit.robust_loss, cfg.fit.robust_f_scale
    k = np.round((f.q - h.q) / TP).astype(int)
    pr_h = ab.temporal_prior_residuals(h.q, ts, sig, kind="prismatic")   # HEAD's Euclidean prior on its own output
    pr_f = ab.temporal_prior_residuals(f.q, ts, sig, kind="revolute")
    qd_h, qdd_h = rates(h.q, ts)
    qd_f, qdd_f = rates(f.q, ts)
    fk = (f.diagnostics.get("final_ls") or {}).get("revolute_branch", {}).get("frame_kind") or ["observed"] * len(ts)
    for t in range(len(ts)):
        frames.append(dict(case=name, provenance=provenance, frame=t, timestamp_s=float(ts[t]), q_raw_head=float(h.q[t]),
                           q_corrected=float(f.q[t]), integer_turns_k=int(k[t]), q_valid=bool(f.q_valid[t]),
                           q_sigma=None if f.q_uncertainty is None else float(f.q_uncertainty[t]), frame_kind=fk[t],
                           qdot_head=float(qd_h[t]), qdot_fixed=float(qd_f[t]), qddot_head=float(qdd_h[t]),
                           qddot_fixed=float(qdd_f[t]),
                           prior_residual_head=float(pr_h[t - 1]) if 0 < t < len(ts) - 1 else None,
                           prior_residual_fixed=float(pr_f[t - 1]) if 0 < t < len(ts) - 1 else None,
                           q_gt=None if q_gt is None else float(q_gt[t])))
    rb = f.diagnostics.get("revolute_branch") or {}
    for lab, c in (("HEAD", h), ("FIXED", f)):
        ls = c.diagnostics.get("final_ls") or {}
        rows.append(dict(case=name, provenance=provenance, code=lab, seed=seed_note, runtime_s=round(out[lab]["s"], 1),
                         training_nll=float(out[lab]["nll"]), ls_cost=ls.get("cost"),
                         temporal_prior_cost_euclidean=prior_cost(c.q, ts, sig, loss, fs, "prismatic"),
                         temporal_prior_cost_circular=prior_cost(c.q, ts, sig, loss, fs, "revolute"),
                         max_abs_dq_rad=float(np.max(np.abs(np.diff(c.q)))),
                         max_abs_qddot=float(np.max(np.abs(rates(c.q, ts)[1]))),
                         axis_change_vs_head_deg=_axis_angle_deg(c.axis_w, h.axis_w),
                         hinge_change_vs_head_m=_line_dist(c.axis_w / np.linalg.norm(c.axis_w), c.origin_w,
                                                           h.axis_w / np.linalg.norm(h.axis_w), h.origin_w),
                         axis_error_vs_gt_deg=None if axis_gt is None else _axis_angle_deg(c.axis_w, axis_gt),
                         q_rmse_vs_gt_rad=None if q_gt is None else float(np.sqrt(np.mean(
                             (np.sign(float(c.axis_w @ axis_gt)) * c.q - q_gt) ** 2))),
                         covariance=("schur_condition=%.3g" % ls["schur_condition"]) if "schur_condition" in ls
                         else ls.get("covariance_error"),
                         branch_status=rb.get("status") if lab == "FIXED" else "n/a (pre-fix)",
                         winding=rb.get("winding") if lab == "FIXED" else None,
                         seed_samples_corrected=(rb.get("em") or {}).get("seed", {}).get("n_corrected")
                         if lab == "FIXED" else None,
                         solver_samples_corrected=rb.get("n_solver_samples_corrected") if lab == "FIXED" else None,
                         objective_parity=(rb.get("objective_parity") or {}).get("abs_cost_difference")
                         if lab == "FIXED" else None,
                         resolves=rb.get("resolves") if lab == "FIXED" else None,
                         ambiguous_gaps=len(rb.get("ambiguous_gaps") or []) if lab == "FIXED" else None))
    plots.append((name, provenance, ts, h.q, f.q, np.asarray(fk), q_gt))


# --------------------------------------------------------------------------- cached real scenes
def real_case(run_root: Path, rows, frames, plots, notes):
    from estimotion_2part.joint_discovery.config import load_joint_discovery_config
    from estimotion_2part.joint_discovery.observations import TrackObservations, load_scene_cameras
    fit = run_root / "discovery" / "fit"
    man = json.loads((fit / "manifest.json").read_text())
    cj = json.loads((fit / "joint_candidates.json").read_text())
    scene = Path(json.loads((run_root / "run_manifest.json").read_text())["scene"])
    obs = TrackObservations.load(fit / "tracks_observations.npz")
    calibs, _ = load_scene_cameras(scene, list(obs.camera_ids))
    cfg = load_joint_discovery_config(man["config"])
    ref = int(next(iter(cj["candidates"].values()))["reference_time_index"]) if cj["candidates"] else None
    name = run_root.name.split("_multiview")[0]
    out = {}
    for lab, pkg in (("HEAD", "jd_head"), ("FIXED", "estimotion_2part.joint_discovery")):
        MS = _mod(pkg, "model_selection")
        t0 = time.time()
        fr = MS.fit_joint_hypotheses(obs, calibs, cfg, ref=ref)
        out[lab] = dict(fit=fr, s=time.time() - t0)
    for kind in ("revolute", "prismatic"):
        ch, cf = out["HEAD"]["fit"].candidates.get(kind), out["FIXED"]["fit"].candidates.get(kind)
        if ch is None or cf is None:
            notes.append(f"{name}: no {kind} candidate (HEAD {ch is not None}, fixed {cf is not None})")
            continue
        if kind == "prismatic":
            same = (np.array_equal(ch.q, cf.q) and np.array_equal(ch.axis_w, cf.axis_w)
                    and np.array_equal(ch.canonical_anchors_w, cf.canonical_anchors_w, equal_nan=True))
            rows.append(dict(case=name, provenance="REAL cached tracks (final fit only)", code="PRISMATIC HEAD vs FIXED",
                             seed="fit_joint_hypotheses", runtime_s=round(out["FIXED"]["s"], 1),
                             ls_cost=(cf.diagnostics.get("final_ls") or {}).get("cost"),
                             branch_status="bitwise identical" if same else "DIFFERS",
                             max_abs_dq_rad=float(np.max(np.abs(cf.q - ch.q)))))
            continue
        _emit(f"{name}_revolute", "REAL cached tracks (final fit only)",
              dict(HEAD=dict(c=ch, nll=float("nan"), s=out["HEAD"]["s"]), FIXED=dict(c=cf, nll=float("nan"),
                                                                                         s=out["FIXED"]["s"])),
              obs.frame_map.timestamp_s, cfg, rows, frames, plots, seed_note="fit_joint_hypotheses (all seeds)")


def downstream_real(run_root: Path, ext_root: Path | None, down, notes):
    """Authority from the cached (historical) discovery run and the frozen-joint extension re-run on cached frames."""
    from estimotion_2part.joint_discovery.integration_contract import JointAuthority, authority_from_discovery
    from estimotion_2part.joint_discovery.frozen_joint_extension import extend_authority
    from estimotion_2part.joint_discovery.observations import TrackObservations, concatenate_observations
    name = run_root.name.split("_multiview")[0]
    man = json.loads((run_root / "run_manifest.json").read_text())
    scene = Path(man["scene"])
    kind = man.get("discovery_decision")
    if kind not in ("revolute", "prismatic"):
        notes.append(f"{name}: discovery decision {kind}: no authority comparison")
        return
    fit = run_root / "discovery" / "fit"
    a_new = authority_from_discovery(fit, kind, scene, man["cameras"], decision_status="candidate")
    row = dict(scene=name, kind=kind, stage="authority_from_discovery (historical fit, read-only)",
               authority_id_new=a_new.authority_id()[:16], branch=json.dumps({k: v for k, v in a_new.revolute_branch().items()
                                                                             if k in ("source", "winding", "winding_certified",
                                                                                      "n_samples_corrected_here",
                                                                                      "max_abs_step_rad")}))
    down.append(row)
    clip_dir = Path(man["branch_dirs"][kind]) / "joint_authority" / "v000"
    if ext_root is None or not (ext_root / name).is_dir() or not clip_dir.is_dir():
        down.append(dict(scene=name, kind=kind, stage="frozen-joint extension", status="NOT_RUN",
                         reason="no cached extension observations / clip authority"))
        return
    parent = JointAuthority.load(clip_dir)
    old_dirs = sorted((ext_root / name).glob("authority_v[0-9][0-9][0-9]"))
    obs_files = sorted((ext_root / name).glob("obs_cam_*.npz"))
    parts = [TrackObservations.load(p) for p in obs_files]
    obs = parts[0] if len(parts) == 1 else concatenate_observations(parts)
    t0 = time.time()
    res = extend_authority(parent, obs)
    old = JointAuthority.load(old_dirs[-1]) if old_dirs else None
    row = dict(scene=name, kind=kind, stage="frozen-joint extension (cached frames, fixed code)", status=res["status"],
               runtime_s=round(time.time() - t0, 1), parent_authority_id=parent.authority_id()[:16],
               old_extension_authority=None if old is None else old_dirs[-1].name)
    if res["authority"] is not None and old is not None and len(old.q) == len(res["authority"].q):
        q_new, q_old = res["authority"].q, old.q
        row.update(max_abs_q_change_vs_previous_extension=float(np.max(np.abs(q_new - q_old))),
                   max_abs_pose_change_rad=float(np.max(np.abs(ab.wrap_pi(q_new - q_old)))) if kind == "revolute" else None,
                   max_abs_step_new=float(np.max(np.abs(np.diff(q_new)))), max_abs_step_old=float(np.max(np.abs(np.diff(q_old)))),
                   winding=(res["authority"].derived_from.get("revolute_branch") or {}).get("winding"),
                   winding_certified=res["authority"].winding_certified())
    elif res["authority"] is not None:
        row.update(note="previous extension has a different frame set: compared by status only")
    row["physx_replay"] = ("NOT_RUN here: M, c / PhysX are re-estimated by the asset chain (step 3), which now treats "
                           "every revolute result made before this branch contract as stale")
    down.append(row)


# --------------------------------------------------------------------------- output
def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def plot(out, plots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, prov, ts, qh, qf, fk, q_gt in plots:
        fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
        obs = fk == "observed"
        ax[0].plot(ts, qh, "-", color="#c0392b", lw=1, label="HEAD (pre-fix) q")
        ax[0].plot(ts, qf, "-", color="#1f6fb2", lw=1.6, label="fixed q (one continuous angle)")
        ax[0].plot(ts[obs], qf[obs], "o", color="#1f6fb2", ms=3.5, label="visually constrained")
        ax[0].plot(ts[~obs], qf[~obs], "s", mfc="none", color="#1f6fb2", ms=5, label="interpolated / extrapolated")
        if q_gt is not None:
            ax[0].plot(ts, q_gt, ":", color="k", lw=1, label="synthetic ground truth")
        ax[0].set_ylabel("q [rad]")
        ax[0].legend(fontsize=7, loc="best")
        ax[0].set_title(f"{name}\n{prov}", fontsize=9)
        ax[1].plot(ts, np.gradient(qh, ts), "-", color="#c0392b", lw=1, label="HEAD qdot")
        ax[1].plot(ts, np.gradient(qf, ts), "-", color="#1f6fb2", lw=1.6, label="fixed qdot")
        ax[1].set_ylabel("qdot [rad/s]")
        ax[1].set_xlabel("t [s]")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"{name}_q_comparison.png", dpi=130)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--results-root", type=Path, default=None, help="results_<dd_mm_yy> with cached real runs")
    ap.add_argument("--scenes", nargs="*", default=None, help="substrings of job names (default: every job)")
    ap.add_argument("--runs", nargs="*", type=Path, default=[], help="cached job dirs (discovery/fit + run_manifest.json)")
    ap.add_argument("--baseline-commit", default="3f93fec", help="pre-fix commit to compare against")
    ap.add_argument("--synthetic", action="store_true", help="also run the generated 2 pi spike scenes")
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty (append-only outputs: choose a new directory)")
    a.out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="branch_head_"))
    head_sha = head_package(tmp, a.baseline_commit)
    rows, frames, plots, down, notes = [], [], [], [], []
    if a.synthetic:
        for name, spec in PATTERNS.items():
            print(f"[synthetic] {name}", flush=True)
            synthetic_case(name, spec, rows, frames, plots)
    runs = [Path(r) for r in a.runs]
    ext = None
    if a.results_root is not None:
        ja = a.results_root / "forceartgs_joint_aware"
        ext = a.results_root / "joint_states_extended"
        ext = ext if ext.is_dir() else None
        found = sorted(p for p in ja.glob("*_joint_aware_full") if p.is_dir()
                       and (p / "discovery" / "fit" / "tracks_observations.npz").is_file()
                       and (not a.scenes or any(sc in p.name for sc in a.scenes)))
        if not found:
            notes.append(f"no cached job with discovery/fit/tracks_observations.npz under {ja}")
        runs += found
    for run in runs:
        print(f"[run] {run.name}", flush=True)
        try:
            real_case(run, rows, frames, plots, notes)
            downstream_real(run, ext, down, notes)
        except Exception as e:                              # one broken cached run must not hide the others
            notes.append(f"{run.name}: FAILED {type(e).__name__}: {e}")
    write_csv(a.out / "fit_summary.csv", rows)
    write_csv(a.out / "baseline_vs_fixed.csv", frames)
    write_csv(a.out / "downstream_summary.csv", down or [dict(status="NOT_RUN")])
    plot(a.out, plots)
    (a.out / "branch_contract.json").write_text(json.dumps(dict(ab.contract(), head_commit=head_sha,
                                                                notes=notes), indent=1))
    print(json.dumps(dict(out=str(a.out), notes=notes), indent=1))


if __name__ == "__main__":
    main()
