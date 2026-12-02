"""Rigid-motion closure of the REVOLUTE / PRISMATIC candidates (FORCEARTGS_CODEX_RIGID_MOTION_CLOSURE_P0).

A revolute explanation must satisfy ONE rigid transformation linking its rotation, its hinge line and the measured
3D displacement of the moving material points:

    dX_obs(c,k,i) = X_b - X_a                                   (track i, camera c, interval k; same samples for all)
    dX_R          = [R(a_R, dq) - I] (X_a - o_R)                (fixed hinge line o_R + s a_R)
    dX_P          = a_P dq_P

Two closure tests per camera (never a pivot-size vote, never the interface distance used as a radius):

1. camera rotation plausibility -- the camera's OWN interval rotation R_cam(c,k) (full axis-angle; the projection on
   a_R is reported too) inserted about the frozen hinge line: does it reproduce the measured travel?  A 46 deg rotation
   about a hinge 1.9 m away predicts ~1.5 m of travel; 5.6 cm measured => CAMERA_ROTATION_KINEMATICALLY_INCONSISTENT.
2. candidate fit closure -- the frozen fitted dq_R / dq_P on the training intervals and on the held-out blocks
   (held-out q = training-only interpolation; nothing is re-fitted on held-out frames).

Residual statistic (per camera, per interval, identical track set for every hypothesis): the residual vector is
averaged inside 5 cm spatial clusters (a cluster is one failure mode; thousands of tracks are not independent), whitened
by the cluster-mean sigma (PointTable.S at both endpoints) -- for the camera-rotation hypotheses plus the propagated
uncertainty of the camera's own interval rotation (cluster jackknife) about the pivot -- chi2 per dof, median over
clusters. It is normalised by the
camera's own best rigid fit on the same tracks (K = Kabsch R_cam, t_cam) or by 1 when the noise model is
conservative:  rho_h = sqrt(chi2_h / max(chi2_K, 1)).  An interval FAILS a hypothesis at rho > fail_ratio, passes at
rho <= pass_ratio.

Camera verdict for a hypothesis = share of the camera's claimed rotation (sum |theta_k|; camera-rotation test) or of
the measured travel (fit closures) that lies in failing / passing intervals: FAIL when >= fail_share of it is
inconsistent, PASS when >= pass_share is consistent and < 1 - pass_share inconsistent, ABSTAIN otherwise or when
support, clusters, intervals, timestamps or uncertainty are inadequate.

Restricted refit (diagnostic, training blocks only): when the frozen R hinge fails, a hinge line through an OBSERVED
interface point with the fitted axis (or the hinge-free field axis) is refitted on the training intervals, then scored
on the held-out blocks. It never replaces the candidate geometry; it only prevents declaring P without assessing R.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

CLOSURE_DEFAULTS = dict(
    closure_voxel_m=0.05,          # spatial cluster size (one surface failure mode)
    closure_min_tracks=12,         # tracks with 3D at both endpoints in one camera interval
    closure_min_clusters=4,
    closure_min_intervals=3,       # valid intervals per camera and split
    closure_pass_ratio=2.0,        # rho <= this: the hypothesis closes the interval within measured noise
    closure_fail_ratio=3.0,        # rho > this: mismatch well beyond measured noise
    closure_fail_share=0.5,        # FAIL: >= this share of rotation / travel in failing intervals
    closure_pass_share=0.75,       # PASS: >= this share in closing intervals
    closure_rotation_k_sd=2.0,     # a camera interval rotation confirms only when |theta| >= k x its own sd
    closure_net_ratio=3.0,         # clip level: chord of the CI-lower-bound angle about the hinge > this x (travel+null)
    refit_max_points=200,          # interface points tried as hinge points by the restricted refit
)
HYPOTHESES = ("K", "T", "CAM_R", "CAM_R_PROJ", "R_FIT", "P_FIT", "R_REFIT", "CAM_R_REFIT")
PASS, FAIL, ABSTAIN = "PASS", "FAIL", "ABSTAIN"


# ============================================================================================ geometry
def _unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def rodrigues(u, th):
    u = _unit(u)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _log_so3(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - th < 1e-6:
        ev, V = np.linalg.eigh((R + R.T) / 2)
        return V[:, -1] * th
    return w * th / (2 * np.sin(th))


def _kabsch(P, Q, w):
    w = w / w.sum()
    mp, mq = w @ P, w @ Q
    H = ((P - mp) * w[:, None]).T @ (Q - mq)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, mq - R @ mp


def best_angle_about_line(P, Q, w, u, o):
    """Closed-form rotation angle about the fixed line (o, u) best mapping P to Q (weighted)."""
    u = _unit(u)
    Pp, Qp = P - o, Q - o
    Pp = Pp - np.outer(Pp @ u, u)
    Qp = Qp - np.outer(Qp @ u, u)
    s = np.sum(w * (np.cross(Pp, Qp) @ u))
    c = np.sum(w * np.einsum("ij,ij->i", Pp, Qp))
    return float(np.arctan2(s, c))


def _clusters(P, voxel):
    key = np.floor(np.asarray(P, float) / voxel).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.ravel()


def _skew(r):
    return np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])


def cluster_chi2(e, sig, cl, P=None, rot_cov=None, pivot=None) -> float:
    """Median over spatial clusters of the whitened cluster-mean residual, chi2 per dof. With ``rot_cov`` (the camera
    interval's rotation covariance) and ``pivot``, the prediction's own uncertainty -- a rotation error dw moves a point
    by dw x (X - pivot), common to the whole cluster -- is added to the cluster variance (a precise pivot test for a
    near hinge, an honest one for a far hinge)."""
    vals = []
    for g in np.unique(cl):
        k = cl == g
        m = e[k].mean(0)
        v = float(np.mean(sig[k] ** 2)) / k.sum()
        if rot_cov is not None and pivot is not None and P is not None:
            Sx = _skew(P[k].mean(0) - pivot)
            v += float(np.trace(Sx @ rot_cov @ Sx.T)) / 3
        vals.append(float(m @ m) / (3 * max(v, 1e-18)))
    return float(np.median(vals)) if vals else np.nan


# ============================================================================================ per interval
def _q_ok(q, T):
    return q is not None and len(np.asarray(q)) == T and np.all(np.isfinite(np.asarray(q, float)))


def interval_closure(P, Q, sig, cands, a, b, *, refit=None, cfg=None, rot_cov=None) -> dict:
    """All hypotheses on ONE track set (P at frame a, Q at frame b, per-track endpoint sigma). ``rot_cov``: cluster-
    jackknife covariance [rad^2] of the camera's interval rotation, propagated into the camera-rotation hypotheses."""
    c = dict(CLOSURE_DEFAULTS, **(cfg or {}))
    cl = _clusters(P, c["closure_voxel_m"])
    w = 1.0 / sig ** 2
    Rk, tk = _kabsch(P, Q, w)
    wcen = (w @ P) / w.sum()
    rv = _log_so3(Rk)
    th_cam = float(np.linalg.norm(rv))
    d_obs = np.linalg.norm(Q - P, axis=1)
    H = dict(K=P @ Rk.T + tk, T=P + np.average(Q - P, axis=0, weights=w))
    rc = None if rot_cov is None else np.asarray(rot_cov, float)
    pivots = {}
    row = dict(frame_a=int(a), frame_b=int(b), n_tracks=int(len(P)), n_clusters=int(len(np.unique(cl))),
               camera_rotation_sd_deg=None if rc is None else float(np.degrees(np.sqrt(np.trace(rc)))),
               sigma_median_m=float(np.median(sig)), observed_travel_median_m=float(np.median(d_obs)),
               observed_travel_p90_m=float(np.percentile(d_obs, 90)), observed_mean_displacement_m=
               np.average(Q - P, axis=0, weights=w).tolist(), camera_rotation_deg=float(np.degrees(th_cam)),
               camera_rotation_axis=None if th_cam < 1e-9 else (rv / th_cam).tolist())
    R = cands.get("revolute") or {}
    if R.get("axis") is not None and R.get("origin") is not None:
        uR, oR = _unit(R["axis"]), np.asarray(R["origin"], float)
        ostar = oR + ((wcen - oR) @ uR) * uR                    # hinge-line point nearest the support
        H["CAM_R"] = ostar + (P - ostar) @ Rk.T
        th_proj = float(rv @ uR)
        H["CAM_R_PROJ"] = ostar + (P - ostar) @ rodrigues(uR, th_proj).T
        pivots["CAM_R"] = pivots["CAM_R_PROJ"] = ostar
        rad = np.linalg.norm(np.cross(uR, P - oR), axis=1)
        along = np.abs((Q - P) @ uR)
        row.update(camera_rotation_projected_deg=float(np.degrees(th_proj)),
                   camera_axis_vs_hinge_deg=None if th_cam < 1e-9 else float(np.degrees(np.arccos(
                       min(1.0, abs(rv @ uR) / th_cam)))),
                   hinge_radial_distance_median_m=float(np.median(rad)),
                   hinge_radial_distance_p90_m=float(np.percentile(rad, 90)),
                   along_hinge_axis_displacement_median_m=float(np.median(along)),
                   chord_implied_rotation_median_deg=float(np.degrees(np.median(
                       2 * np.arcsin(np.clip(d_obs / (2 * np.maximum(rad, 1e-9)), 0, 1))))),
                   camera_rotation_predicted_travel_median_m=float(np.median(np.linalg.norm(H["CAM_R"] - P, axis=1))))
        if R.get("q") is not None:
            dq = float(R["q"][b] - R["q"][a])
            H["R_FIT"] = oR + (P - oR) @ rodrigues(uR, dq).T
            row["r_fit_dq_deg"] = float(np.degrees(dq))
    Pc = cands.get("prismatic") or {}
    if Pc.get("axis") is not None and Pc.get("q") is not None:
        uP = _unit(Pc["axis"])
        dqp = float(Pc["q"][b] - Pc["q"][a])
        H["P_FIT"] = P + uP * dqp
        row["p_fit_dq_m"] = dqp
    if refit is not None:
        uF, oF = _unit(refit["axis"]), np.asarray(refit["origin"], float)
        dqf = float(np.interp(b, refit["t"], refit["q"]) - np.interp(a, refit["t"], refit["q"]))
        H["R_REFIT"] = oF + (P - oF) @ rodrigues(uF, dqf).T
        of = oF + ((wcen - oF) @ uF) * uF
        H["CAM_R_REFIT"] = of + (P - of) @ Rk.T
        pivots["CAM_R_REFIT"] = of
        row["r_refit_dq_deg"] = float(np.degrees(dqf))
    chi = {h: cluster_chi2(Q - Qh, sig, cl, P, rc, pivots.get(h)) for h, Qh in H.items()}
    floor = max(chi["K"], 1.0)
    row["chi2_floor"] = floor
    row["hyp"] = {}
    for h, Qh in H.items():
        e = np.linalg.norm(Q - Qh, axis=1)
        dp = np.linalg.norm(Qh - P, axis=1)
        row["hyp"][h] = dict(chi2=chi[h], rho=float(np.sqrt(chi[h] / floor)), rmse_m=float(np.sqrt(np.mean(e ** 2))),
                             median_m=float(np.median(e)), p95_m=float(np.percentile(e, 95)),
                             predicted_travel_median_m=float(np.median(dp)),
                             predicted_travel_p90_m=float(np.percentile(dp, 90)))
    return row


# ============================================================================================ verdicts
def hypothesis_verdict(rows, hyp, weight="travel", cfg=None) -> dict:
    """Camera-level PASS / FAIL / ABSTAIN for one hypothesis over the valid intervals of one split."""
    c = dict(CLOSURE_DEFAULTS, **(cfg or {}))
    rr = [r for r in rows if r.get("status") == "OK" and hyp in r.get("hyp", {})]
    if len(rr) < c["closure_min_intervals"]:
        return dict(verdict=ABSTAIN, reason=f"{len(rr)} valid intervals < {c['closure_min_intervals']}",
                    n_intervals=len(rr))
    rho = np.array([r["hyp"][hyp]["rho"] for r in rr])
    wt = np.array([abs(r["camera_rotation_deg"]) if weight == "rotation" else r["observed_travel_median_m"]
                   for r in rr])
    if wt.sum() <= 1e-12:
        return dict(verdict=ABSTAIN, reason=f"no {weight} to test", n_intervals=len(rr))
    if weight == "rotation":
        # an interval can CONFIRM a rotation only when that rotation is resolved against its own uncertainty
        # (|theta| >= k sd); a mismatch that survives the propagated uncertainty is a FAIL either way
        sd = np.array([r.get("camera_rotation_sd_deg") if r.get("camera_rotation_sd_deg") is not None else np.inf
                       for r in rr])
        resolved = wt >= c["closure_rotation_k_sd"] * sd
    else:
        resolved = np.ones(len(rr), bool)
    fail = float(wt[rho > c["closure_fail_ratio"]].sum() / wt.sum())
    ok = float(wt[(rho <= c["closure_pass_ratio"]) & resolved].sum() / wt.sum())
    out = dict(n_intervals=len(rr), weight=weight, total_weight=float(wt.sum()), inconsistent_share=fail,
               resolved_share=float(wt[resolved].sum() / wt.sum()),
               consistent_share=ok, median_rho=float(np.median(rho)), max_rho=float(rho.max()),
               failing_intervals=[(r["frame_a"], r["frame_b"]) for r, x in zip(rr, rho) if x > c["closure_fail_ratio"]])
    if fail >= c["closure_fail_share"]:
        out.update(verdict=FAIL, reason=f"{100 * fail:.0f}% of the {weight} lies in intervals mis-predicted by > "
                                        f"{c['closure_fail_ratio']} x the measured noise (max {rho.max():.1f} x)")
    elif ok >= c["closure_pass_share"] and fail < 1 - c["closure_pass_share"]:
        out.update(verdict=PASS, reason=f"{100 * ok:.0f}% of the {weight} closes within {c['closure_pass_ratio']} x "
                                        "the measured noise" + (" (resolved intervals only)" if weight == "rotation"
                                                                 else ""))
    else:
        out.update(verdict=ABSTAIN, reason=f"unresolved: {100 * ok:.0f}% closing, {100 * fail:.0f}% failing")
    return out


def paired_heldout(rows, h1, h2, n_boot=2000, seed=0) -> dict:
    """Paired held-out comparison on IDENTICAL tracks and intervals: d_k = chi2_h2 - chi2_h1 (> 0: h1 closes better).
    Preference only when the interval-bootstrap 95% CI of the mean excludes 0."""
    rr = [r for r in rows if r.get("status") == "OK" and h1 in r.get("hyp", {}) and h2 in r.get("hyp", {})]
    if len(rr) < 2:
        return dict(status=ABSTAIN, n_intervals=len(rr), preference=None, reason="fewer than 2 paired intervals")
    d = np.array([r["hyp"][h2]["chi2"] - r["hyp"][h1]["chi2"] for r in rr])
    rng = np.random.default_rng(seed)
    bm = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = (float(x) for x in np.percentile(bm, [2.5, 97.5]))
    pref = h1 if lo > 0 else (h2 if hi < 0 else None)
    return dict(status="OK", n_intervals=len(rr), sum_delta=float(d.sum()), mean_delta=float(d.mean()), ci95=[lo, hi],
                share_h1_better=float(np.mean(d > 0)), preference=pref,
                semantics=f"delta = chi2({h2}) - chi2({h1}) per held-out interval, same tracks")


def combine_cameras(per_cam: dict) -> dict:
    """FAIL if some camera resolves a failure and none passes; PASS if some passes and none fails; else ABSTAIN."""
    v = {k: (x or {}).get("verdict", ABSTAIN) for k, x in per_cam.items()}
    fails = sorted(k for k, x in v.items() if x == FAIL)
    passes = sorted(k for k, x in v.items() if x == PASS)
    if fails and not passes:
        s = FAIL
    elif passes and not fails:
        s = PASS
    else:
        s = ABSTAIN
    return dict(verdict=s, failing_cameras=fails, passing_cameras=passes, per_camera=v)


# ============================================================================================ restricted refit
def restricted_refit(units, axes, interface_points, train_bounds, cfg=None) -> dict | None:
    """Hinge line through an observed interface point (fitted axis or hinge-free field axis), angles fitted on the
    TRAINING intervals only (closed form per interval), best total training cost. Returns q at the training boundaries
    (cumulative), interpolated elsewhere by the caller."""
    c = dict(CLOSURE_DEFAULTS, **(cfg or {}))
    if interface_points is None or len(interface_points) == 0 or not units:
        return None
    pts = np.asarray(interface_points, float)
    if len(pts) > c["refit_max_points"]:
        pts = pts[np.linspace(0, len(pts) - 1, c["refit_max_points"]).astype(int)]
    best = None
    for ai, u in enumerate(axes):
        if u is None:
            continue
        u = _unit(u)
        for o in pts:
            cost, dqs = 0.0, []
            for (a, b, P, Q, sig, _) in units:
                w = 1.0 / sig ** 2
                th = best_angle_about_line(P, Q, w, u, o)
                Qh = o + (P - o) @ rodrigues(u, th).T
                cost += float(np.sum(w * np.sum((Q - Qh) ** 2, 1)))
                dqs.append((a, b, th))
            if best is None or cost < best["train_cost"]:
                best = dict(axis=u.tolist(), origin=o.tolist(), axis_source=("fitted R axis", "hinge-free field axis")[
                    min(ai, 1)], train_cost=cost, interval_dq=dqs)
    if best is None:
        return None
    # cumulative q on the training boundaries (intervals are consecutive; average duplicated camera estimates)
    per = {}
    for a, b, th in best["interval_dq"]:
        per.setdefault((a, b), []).append(th)
    q, t = [0.0], [int(train_bounds[0])]
    for k in range(len(train_bounds) - 1):
        a, b = int(train_bounds[k]), int(train_bounds[k + 1])
        th = np.asarray(per.get((a, b), [0.0]), float)          # principal increments: circular mean, never +-pi split
        q.append(q[-1] + float(np.arctan2(np.mean(np.sin(th)), np.mean(np.cos(th)))))
        t.append(b)
    best.update(t=t, q=q, net_rotation_deg=float(np.degrees(q[-1] - q[0])),
                note="diagnostic restricted refit on training blocks; held-out blocks use its interpolation")
    best.pop("interval_dq")
    return best


def _refit_support(pc) -> dict:
    """The restricted refit counts as revolute evidence on a camera only when ITS held-out blocks reject the slide
    (P fit FAIL) while the refit hinge closes them, and the camera's own rotations close about the refit hinge. A refit
    that merely matches a translation on short held-out blocks is the inverse problem the spec forbids."""
    rh = (pc.get("r_refit_heldout") or {}).get("verdict")
    ph = (pc.get("p_fit_heldout") or {}).get("verdict")
    cr = (pc.get("camera_rotation_refit") or {}).get("verdict")
    pr = ((pc.get("paired_heldout") or {}).get("R_REFIT_vs_P_FIT") or {}).get("preference")
    if rh == PASS and cr == PASS and (ph == FAIL or pr == "R_REFIT"):
        return dict(verdict=PASS, reason="held-out blocks " + ("reject the slide" if ph == FAIL else
                                                               "prefer the refit hinge over the slide (paired CI)") +
                                         " and close about the refit hinge; the camera's rotations close about it")
    if rh == FAIL or cr == FAIL:
        return dict(verdict=FAIL, reason=f"refit hinge held-out {rh}, camera rotation about it {cr}")
    return dict(verdict=ABSTAIN, reason=f"refit not discriminated from a slide on held-out blocks (refit {rh}, "
                                        f"slide {ph}, camera rotation about the refit {cr})")


# ============================================================================================ evidence
def _units_for(tab, mask, cam_idx, a, b, cfg, seed):
    from .motion_field import estimate_interval_rigid_evidence
    c = dict(CLOSURE_DEFAULTS, **(cfg or {}))
    cid = tab.obs.camera_ids[cam_idx] if cam_idx is not None else None
    has_sig = np.isfinite(tab.S[a]) & np.isfinite(tab.S[b]) & (tab.S[a] > 0) & (tab.S[b] > 0)
    in_cam = np.ones(len(mask), bool) if cam_idx is None else (np.asarray(tab.track_camera) == cam_idx)
    if (mask & in_cam & has_sig).sum() < c["closure_min_tracks"]:
        return None, dict(status="NO_UNCERTAINTY", reason=f"{int((mask & in_cam & has_sig).sum())} tracks with a "
                                                         "finite 3D sigma at both endpoints")
    mask = mask & has_sig
    iv = estimate_interval_rigid_evidence(tab, mask.astype(float), int(a), int(b), None, None, seed=seed,
                                          cameras=None if cid is None else [cid], refine_2d=False,
                                          min_tracks=c["closure_min_tracks"], min_clusters=c["closure_min_clusters"])
    if iv.status != "OK" or iv.inlier_tracks is None:
        return None, dict(status=iv.status, reason=(iv.diagnostics or {}).get("reason", iv.status))
    idx = np.asarray(iv.inlier_tracks)
    P, Q = tab.X[a, idx], tab.X[b, idx]
    sig = np.sqrt(tab.S[a, idx] ** 2 + tab.S[b, idx] ** 2)
    ok = np.isfinite(sig) & (sig > 0) & np.isfinite(P).all(1) & np.isfinite(Q).all(1)
    if ok.sum() < c["closure_min_tracks"]:
        return None, dict(status="NO_UNCERTAINTY", reason=f"{int(ok.sum())} tracks with a finite 3D sigma")
    P, Q, sig = P[ok], Q[ok], sig[ok]
    if len(np.unique(_clusters(P, c["closure_voxel_m"]))) < c["closure_min_clusters"]:
        return None, dict(status="INSUFFICIENT_CLUSTERS", reason="too few spatial clusters")
    if iv.rotation_cov_rad2 is None or not np.all(np.isfinite(iv.rotation_cov_rad2)):
        return None, dict(status="NO_UNCERTAINTY", reason="no rotation covariance (cluster jackknife)")
    return (int(a), int(b), P, Q, sig, np.asarray(iv.rotation_cov_rad2, float)), None


def kinematic_closure_evidence(tab, support, train_bounds, heldout_blocks, cands, *, interface_points=None,
                               field_axis=None, hinge_contradicted=False, cfg=None, seed=0, log=None) -> dict:
    """Per-camera (and pooled) rigid-motion closure of both candidates on the SAME tracks / intervals.

    ``tab``: PointTable over ALL frames (training + held-out), base frame when the base nudge was compensated.
    ``train_bounds``: the training interval boundaries the camera votes use; ``heldout_blocks``: list of held-out
    frame lists (one interval per block, first..last). ``cands``: {kind: dict(axis, origin, q)} with q over all T
    frames (held-out q = training interpolation)."""
    c = dict(CLOSURE_DEFAULTS, **(cfg or {}))
    T = tab.T
    cands = {k: dict(v) for k, v in (cands or {}).items()}
    align = {}
    for k, v in cands.items():
        if v.get("q") is not None and not _q_ok(v["q"], T):
            align[k] = f"q has {len(np.asarray(v['q']))} rows for {T} frames: TIME_MISALIGNED (no broadcasting)"
            v["q"] = None
        elif v.get("q") is not None:
            v["q"] = np.asarray(v["q"], float)
    M = np.asarray(support["M_proposal"], bool)
    splits = dict(train=[(train_bounds[k], train_bounds[k + 1]) for k in range(len(train_bounds) - 1)],
                  heldout=[(int(min(b)), int(max(b))) for b in heldout_blocks or [] if len(b) >= 2])
    groups = {cid: ci for ci, cid in enumerate(tab.obs.camera_ids)}
    groups["pooled"] = None
    units = {g: {s: [] for s in splits} for g in groups}
    skipped = {g: {s: [] for s in splits} for g in groups}
    for g, ci in groups.items():
        for s, ivs in splits.items():
            for a, b in ivs:
                u, why = _units_for(tab, M, ci, a, b, c, seed)
                if u is None:
                    skipped[g][s].append(dict(frame_a=int(a), frame_b=int(b), **why))
                else:
                    units[g][s].append(u)
    # ---------------------------------------------------------------- restricted refit when the frozen hinge fails
    R = cands.get("revolute") or {}
    rows0 = {g: {s: [dict(interval_closure(P, Q, sig, cands, a, b, cfg=c, rot_cov=rc), status="OK")
                     for (a, b, P, Q, sig, rc) in units[g][s]] for s in splits} for g in groups}
    r_fail = hinge_contradicted or any(hypothesis_verdict(rows0[g]["heldout"], "R_FIT", cfg=c)["verdict"] == FAIL or
                                       hypothesis_verdict(rows0[g]["train"], "CAM_R", "rotation", c)["verdict"] == FAIL
                                       for g in groups)
    refit = None
    if r_fail and R.get("axis") is not None:
        cam_units = [u for g in groups if g != "pooled" for u in units[g]["train"]]
        refit = restricted_refit(cam_units, [R.get("axis"), field_axis], interface_points, train_bounds, c)
    rows = {g: {s: [dict(interval_closure(P, Q, sig, cands, a, b, refit=refit, cfg=c, rot_cov=rc), status="OK",
                         split=s, group=g) for (a, b, P, Q, sig, rc) in units[g][s]] for s in splits} for g in groups}
    per = {}
    for g in groups:
        tr, ho = rows[g]["train"], rows[g]["heldout"]
        per[g] = dict(
            camera_rotation=hypothesis_verdict(tr, "CAM_R", "rotation", c),
            camera_rotation_projected=hypothesis_verdict(tr, "CAM_R_PROJ", "rotation", c),
            camera_rotation_refit=hypothesis_verdict(tr, "CAM_R_REFIT", "rotation", c) if refit else None,
            translation=hypothesis_verdict(tr + ho, "T", "travel", c),
            r_fit_train=hypothesis_verdict(tr, "R_FIT", "travel", c),
            r_fit_heldout=hypothesis_verdict(ho, "R_FIT", "travel", c),
            p_fit_train=hypothesis_verdict(tr, "P_FIT", "travel", c),
            p_fit_heldout=hypothesis_verdict(ho, "P_FIT", "travel", c),
            r_refit_heldout=hypothesis_verdict(ho, "R_REFIT", "travel", c) if refit else None,
            n_valid_intervals=dict(train=len(tr), heldout=len(ho)),
            skipped_intervals=skipped[g],
            claimed_rotation_deg=float(sum(abs(r["camera_rotation_deg"]) for r in tr)),
            fitted_hinge_radial_distance_median_m=float(np.median([r["hinge_radial_distance_median_m"] for r in tr]))
            if tr and all(r.get("hinge_radial_distance_median_m") is not None for r in tr) else None,
            observed_travel_m=float(sum(r["observed_travel_median_m"] for r in tr + ho)))
        per[g]["paired_heldout"] = dict(R_FIT_vs_P_FIT=paired_heldout(ho, "R_FIT", "P_FIT", seed=seed),
                                        R_REFIT_vs_P_FIT=paired_heldout(ho, "R_REFIT", "P_FIT", seed=seed)
                                        if refit else None)
        per[g]["refit_supported"] = _refit_support(per[g]) if refit else None
        if log:
            log(f"[closure] {g}: camera rotation {per[g]['camera_rotation']['verdict']} "
                f"({per[g]['camera_rotation'].get('reason')}); R fit held-out {per[g]['r_fit_heldout']['verdict']}, "
                f"P fit held-out {per[g]['p_fit_heldout']['verdict']}")
    cams = [g for g in groups if g != "pooled"]
    cand = dict(
        revolute=dict(heldout=combine_cameras({g: per[g]["r_fit_heldout"] for g in cams}),
                      train=combine_cameras({g: per[g]["r_fit_train"] for g in cams}),
                      camera_rotation=combine_cameras({g: per[g]["camera_rotation"] for g in cams})),
        prismatic=dict(heldout=combine_cameras({g: per[g]["p_fit_heldout"] for g in cams}),
                       train=combine_cameras({g: per[g]["p_fit_train"] for g in cams})),
        translation=combine_cameras({g: per[g]["translation"] for g in cams}))
    if refit is not None:
        cand["revolute"]["restricted_refit"] = dict(
            refit, heldout=combine_cameras({g: per[g]["r_refit_heldout"] for g in cams}),
            camera_rotation=combine_cameras({g: per[g]["camera_rotation_refit"] for g in cams}),
            supported=combine_cameras({g: per[g]["refit_supported"] for g in cams}))
    return dict(schema="forceartgs.kinematic_closure/v1", per_camera={g: per[g] for g in cams},
                pooled=per["pooled"], candidates=cand, time_alignment=align or "OK", config=c,
                intervals=dict(train=[list(x) for x in splits["train"]], heldout=[list(x) for x in splits["heldout"]]),
                rows=[r for g in groups for s in splits for r in rows[g][s]],
                rule="per camera, per interval, identical tracks for every hypothesis; cluster-mean whitened "
                     "residuals normalised by the camera's own rigid fit; verdict = share of the claimed rotation / "
                     "measured travel in failing vs closing intervals")


def write_closure_csv(path, ev) -> None:
    """kinematic_closure_per_camera.csv: one row per (camera, split, interval, hypothesis)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["group", "split", "frame_a", "frame_b", "hypothesis", "n_tracks", "n_clusters", "sigma_median_m",
            "observed_travel_median_m", "observed_travel_p90_m", "predicted_travel_median_m", "predicted_travel_p90_m",
            "rmse_m", "median_m", "p95_m", "chi2", "chi2_floor", "rho", "camera_rotation_deg",
            "camera_rotation_projected_deg", "camera_axis_vs_hinge_deg", "r_fit_dq_deg", "p_fit_dq_m",
            "r_refit_dq_deg", "camera_rotation_sd_deg", "hinge_radial_distance_median_m", "along_hinge_axis_displacement_median_m",
            "chord_implied_rotation_median_deg"]
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in ev.get("rows", []):
            for h, m in r.get("hyp", {}).items():
                d = {k: r.get(k) for k in cols if k in r}
                d.update({k: v for k, v in m.items() if k in cols}, hypothesis=h, group=r.get("group"),
                         split=r.get("split"))
                wr.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()})


def net_rotation_closure(rot: dict, trans: dict, radial_m, cfg=None) -> dict:
    """Clip-level closure on the SAME chained intervals of ONE camera: the smallest rotation the camera itself claims
    (lower bound of its net-rotation CI) about the fitted hinge at the tracks' radial distance predicts a chord
    2 r sin(theta_lo / 2); it must not exceed the measured net travel (plus its own null) by > closure_net_ratio."""
    c = dict(CLOSURE_DEFAULTS, **(cfg or {}))
    ci = rot.get("ci95_deg")
    d, dn = trans.get("norm_m"), trans.get("null_q95_m") or 0.0
    if not rot.get("detected") or ci is None or radial_m is None or d is None:
        return dict(verdict=ABSTAIN, reason="no claimed rotation / hinge radius / travel")
    lo = min(abs(ci[0]), abs(ci[1])) if np.sign(ci[0]) == np.sign(ci[1]) else 0.0
    chord = 2 * radial_m * abs(np.sin(np.radians(lo) / 2))
    allowed = float(np.degrees(2 * np.arcsin(min(1.0, d / (2 * max(radial_m, 1e-9))))))
    out = dict(claimed_ci_lower_deg=float(lo), radial_distance_m=float(radial_m), predicted_chord_m=float(chord),
               measured_travel_m=float(d), travel_null_m=float(dn), angle_allowed_by_travel_deg=allowed)
    if chord > c["closure_net_ratio"] * (d + dn):
        out.update(verdict=FAIL, reason=f"even its CI lower bound {lo:.1f} deg about the hinge {radial_m:.2f} m away "
                                        f"predicts {chord:.2f} m of travel; measured {d:.3f} m (null {dn:.3f} m); the "
                                        f"travel allows {allowed:.1f} deg")
    else:
        out.update(verdict=PASS, reason=f"CI lower bound {lo:.1f} deg predicts {chord:.3f} m <= "
                                        f"{c['closure_net_ratio']} x measured {d:.3f} m")
    return out
