"""Candidate-independent support and structured consistency checks (spec section 3).

* ``S_core``      confident fixed-world tracks (whitened spread small, >= ``min_3d`` depth anchors);
* ``M_proposal``  tracks that demonstrably move (whitened spread large AND metric displacement above the noise),
                  decided *before* and independently of any R/P hypothesis;
* ``U``           everything else -- never silently static.

A base that is itself nudged by the push (a toolbox sliding a few mm on its support while its drawer is pushed in)
would put part of the base into ``M_proposal`` (its few-mm wobble passes a per-track noise test) and the interval fits
would then follow the wrong group.  So the moving test is decided in the frame of the BASE: one rigid motion per frame
is estimated on the static tracks (robust, alternating with each track's canonical position, iterated as the base set
grows), every track's span is re-measured relative to it, and a part counts as moving only if it moves relative to
its base.  Gated: below ``base_min_excursion_m`` (a fixed base) nothing changes; above ``base_max_fraction`` of the
part motion the base is not "nudged" but genuinely moving and is left to the consistency report.

Only training-time observations are used.  The consistency report flags evidence that one 1-DoF rigid field cannot
explain the moving support (second rigid group, moving base, low inlier coverage, tool contamination).
"""
from __future__ import annotations

import numpy as np

from .blocked_statistics import spatial_clusters
from .candidates import _group_median, kabsch, ransac_rigid, track_static_statistics
from .motion_field import PointTable
from .observations import TrackObservations
from .rigid_kinematics import exp_so3, log_so3


def robust_track_displacement(obs: TrackObservations, noise, x=None) -> tuple:
    """Per track: p90 of |X(t) - median_t X(t)| [m] and the median 3D measurement sigma [m] (depth + lateral).
    ``x`` (aligned with the observations) replaces ``obs.x_w``, e.g. positions expressed in the base frame."""
    from .observations import depth_sigma
    N = obs.n_tracks
    h = obs.has_3d & ~obs.depth_edge
    tr, X = obs.track[h], (obs.x_w if x is None else x)[h]
    sz = depth_sigma(obs.z[h], noise, obs.depth_edge[h], obs.depth_cos[h])
    disp, sig = np.full(N, np.nan), np.full(N, np.nan)
    order = np.argsort(tr, kind="stable")
    tr, X, sz = tr[order], X[order], sz[order]
    bounds = np.flatnonzero(np.diff(tr)) + 1
    for g, x, s in zip(np.split(tr, bounds), np.split(X, bounds), np.split(sz, bounds)):
        if len(g):
            d = np.linalg.norm(x - np.median(x, 0), axis=1)
            disp[g[0]] = np.percentile(d, 90)
            sig[g[0]] = np.median(s)
    return disp, sig


def estimate_base_motion(obs: TrackObservations, base_tracks, *, n_iter=4, min_tracks=30, huber_m=0.002,
                         reference_time=None, smooth_window=None) -> dict:
    """One rigid motion per frame of the base: X_i(t) ~ R_t Y_i + p_t over the ``base_tracks``.

    Alternates canonical positions Y_i (median of the back-transformed observations; tracks may appear and disappear)
    with a robust (Huber-IRLS) Kabsch per frame.  Gauge: ``reference_time`` (when it has enough base observations,
    e.g. a joint authority's reference frame), else the frame with the most base observations, is the identity.
    Frames with fewer than ``min_tracks`` base observations copy the nearest fitted frame.
    ``smooth_window`` (odd): a nudge is a slow, coherent rigid motion while the per-frame fit jitters white; the fitted
    poses (translation and rotation vector) are replaced by their running median over that many fitted frames, the
    excursion is measured on the smoothed motion and ``jitter_m`` (robust sd of raw - smoothed probe displacement) is
    reported so a caller can require the excursion to stand above it."""
    T, N = obs.frame_map.T, obs.n_tracks
    h = obs.has_3d & ~obs.depth_edge
    keep = h & np.asarray(base_tracks, bool)[obs.track]
    tr, t, X = obs.track[keep], obs.time[keep], obs.x_w[keep]
    R, p = np.tile(np.eye(3), (T, 1, 1)), np.zeros((T, 3))
    counts = np.bincount(t, minlength=T)
    fitted = counts >= min_tracks
    if fitted.sum() < 2:
        return dict(status="NOT_TESTABLE", reason=f"fewer than 2 frames with >= {min_tracks} base observations",
                    R=R, p=p, fitted=fitted)
    ref = int(reference_time) if (reference_time is not None and 0 <= int(reference_time) < T
                                  and fitted[int(reference_time)]) else int(np.argmax(counts))
    Y = None
    for _ in range(n_iter):
        Xb = np.einsum("nji,nj->ni", R[t], X - p[t])
        Y = np.stack([_group_median(tr, Xb[:, d], N) for d in range(3)], 1)
        Yt = Y[tr]
        for k in np.flatnonzero(fitted):
            m = t == k
            A, B = Yt[m], X[m]
            w = np.ones(len(A))
            for _ in range(3):
                Rk, pk = kabsch(A, B, w)
                r = np.linalg.norm(A @ Rk.T + pk - B, axis=1)
                c = max(huber_m, 3 * 1.4826 * float(np.median(r)))
                w = np.minimum(1.0, c / np.maximum(r, 1e-12))
            R[k], p[k] = Rk, pk
        Rr, pr = R[ref].copy(), p[ref].copy()           # gauge: T_ref = identity
        R = R @ Rr.T
        p = p - np.einsum("tij,j->ti", R, pr)
    idx = np.flatnonzero(fitted)
    Yb = Y[np.unique(tr)]
    Yb = Yb[np.isfinite(Yb).all(1)]
    lo, hi = np.percentile(Yb, 5, 0), np.percentile(Yb, 95, 0)
    probes = np.array([[a[0], b[1], c[2]] for a in (lo, hi) for b in (lo, hi) for c in (lo, hi)] + [Yb.mean(0)])
    jitter = None
    if smooth_window and int(smooth_window) >= 3 and len(idx) >= 3:
        h = int(smooth_window) // 2
        w_raw, p_raw = log_so3(R[idx]), p[idx].copy()
        w_s = np.stack([np.median(w_raw[max(0, i - h):i + h + 1], 0) for i in range(len(idx))])
        p_s = np.stack([np.median(p_raw[max(0, i - h):i + h + 1], 0) for i in range(len(idx))])
        R_s = np.asarray(exp_so3(w_s), float)
        d = (np.einsum("tij,kj->tki", R[idx], probes) + p_raw[:, None]) - \
            (np.einsum("tij,kj->tki", R_s, probes) + p_s[:, None])
        dn = np.linalg.norm(d, axis=2)                                 # [frames, probes]
        jitter = float(np.max(1.4826 * np.median(np.abs(dn - np.median(dn, 0)), 0) + np.median(dn, 0)))
        R[idx], p[idx] = R_s, p_s
    for k in np.flatnonzero(~fitted):                  # nearest fitted frame
        j = idx[np.argmin(np.abs(idx - k))]
        R[k], p[k] = R[j], p[j]
    P = np.einsum("tij,kj->tki", R[fitted], probes) + p[fitted][:, None, :]
    exc = 2 * np.percentile(np.linalg.norm(P - np.median(P, 0), axis=2), 90, axis=0)
    ang = np.degrees(np.arccos(np.clip((np.trace(R[fitted], axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return dict(status="OK", R=R, p=p, fitted=fitted, reference_time=ref, excursion_m=float(exc.max()),
                max_rotation_deg=float(ang.max()), max_translation_m=float(np.linalg.norm(p[fitted], axis=1).max()),
                n_base_tracks=int(len(Yb)), n_fitted_frames=int(fitted.sum()), jitter_m=jitter,
                smooth_window=int(smooth_window) if jitter is not None else None)


def _to_base_frame(obs: TrackObservations, R, p):
    x = obs.x_w.copy()
    h = np.isfinite(x).all(1)
    t = obs.time[h]
    x[h] = np.einsum("nji,nj->ni", R[t], x[h] - p[t])
    return x


def candidate_independent_support(obs: TrackObservations, noise, *, static_chi2=4.0, min_disp_m=0.008,
                                  k_sigma=7.0, min_3d=3, base_compensation=True, base_min_excursion_m=0.003,
                                  base_max_fraction=0.25, relative_span_fraction=0.1, base_outer_iterations=3,
                                  base_seed_fraction=0.1) -> dict:
    """S/M/U from per-track motion significance, decided before (and independently of) any R/P hypothesis.

    span = 2 * p90 |X(t) - median X| (~ the full motion range of a monotonic track, robust to single outliers).
    M: span >= max(min_disp_m, k_sigma * sigma_track).  For pure noise span ~ 5 sigma, so k_sigma = 7 keeps static
    tracks out.  S: chi2/dof of a fixed point < static_chi2 AND span < max(2.5 * sigma, 5 mm).  Everything else: U.
    No per-frame whitened chi2 threshold decides M -- it averages motion over stationary frames and loses short arcs.

    Base frame (module docstring): with ``base_compensation`` the M test uses the span RELATIVE TO THE BASE when the
    base itself moved by >= ``base_min_excursion_m`` and by <= ``base_max_fraction`` x the part motion (p90 span of
    the moving tracks); otherwise the world span, unchanged.  Relative cut: M also needs span >=
    ``relative_span_fraction`` x that p90 part span (a centimetre of wobble is not the part when the part moves 20 cm);
    tracks failing only this cut go to U, never to S.  The base is seeded with the world-static tracks plus every
    low-motion track (span < ``base_seed_fraction`` x the p90 world span of the noise-passing tracks): a base that
    slides as a whole above the noise has no world-static track at all, but its motion is still small next to the
    part's; part tracks that enter the seed are a minority the robust per-frame fit rejects."""
    st = track_static_statistics(obs, noise, None)
    n2d, n3d = obs.per_track_counts()
    disp, sig = robust_track_displacement(obs, noise)
    span = 2 * disp
    sig = np.nan_to_num(sig, nan=np.inf)
    ok3 = (n3d >= min_3d) & np.isfinite(span)
    thr = np.maximum(min_disp_m, k_sigma * sig)
    static_span = np.maximum(2.5 * sig * 2, 0.005)
    s_world = ok3 & (span < thr) & (st["chi2_per_dof"] < static_chi2) & (span < static_span)
    span_used, base_rep = span, dict(status="DISABLED", applied=False)
    if base_compensation:
        mv_w = ok3 & (span >= thr)
        part_w = float(np.percentile(span[mv_w], 90)) if mv_w.any() else 0.0
        base, bm = s_world | (ok3 & (span < base_seed_fraction * part_w)), None
        for it in range(base_outer_iterations):
            bm = estimate_base_motion(obs, base)
            if bm["status"] != "OK":
                break
            d_b, _ = robust_track_displacement(obs, noise, x=_to_base_frame(obs, bm["R"], bm["p"]))
            span_b = 2 * d_b
            new = ok3 & np.isfinite(span_b) & (span_b < static_span)
            changed = int((new != base).sum())
            base = new
            if changed <= 0.01 * max(int(base.sum()), 1):
                break
        if bm is None or bm["status"] != "OK":
            base_rep = dict(status=(bm or {}).get("status", "NOT_TESTABLE"), applied=False,
                            reason=(bm or {}).get("reason", "no static tracks"))
        else:
            mv_b = ok3 & np.isfinite(span_b) & (span_b >= thr)
            part = float(np.percentile(span_b[mv_b], 90)) if mv_b.any() else 0.0
            exc = bm["excursion_m"]
            applied = bool(exc >= base_min_excursion_m and part > 0 and exc <= base_max_fraction * part)
            reason = ("base nudged: part spans measured relative to the base" if applied else
                      f"base excursion {1000 * exc:.1f} mm < {1000 * base_min_excursion_m:.1f} mm (fixed base)"
                      if exc < base_min_excursion_m else
                      f"base excursion {1000 * exc:.1f} mm > {base_max_fraction:.0%} of the part motion "
                      f"{1000 * part:.1f} mm: genuinely moving base, not compensated")
            base_rep = dict(status="OK", applied=applied, reason=reason, excursion_m=exc, part_p90_span_m=part,
                            max_rotation_deg=bm["max_rotation_deg"], max_translation_m=bm["max_translation_m"],
                            n_base_tracks=bm["n_base_tracks"], n_fitted_frames=bm["n_fitted_frames"],
                            reference_time=bm["reference_time"], outer_iterations=it + 1,
                            per_frame_translation_m=[[round(float(v), 6) for v in row] for row in bm["p"]],
                            per_frame_rotation_deg=[round(float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))), 4)
                                                    for r in bm["R"]])
            if applied:
                span_used = span_b
    m_noise = ok3 & np.isfinite(span_used) & (span_used >= thr)
    part_span = float(np.percentile(span_used[m_noise], 90)) if m_noise.any() else 0.0
    m_prop = m_noise & (span_used >= relative_span_fraction * part_span)
    s_core = s_world & ~m_prop
    unknown = ~(s_core | m_prop)
    return dict(S_core=s_core, M_proposal=m_prop, U=unknown, chi2_per_dof=st["chi2_per_dof"],
                max_disp_m=st["max_disp_m"], robust_disp_m=span_used, robust_disp_world_m=span, n3d=n3d,
                base_compensation=base_rep,
                counts=dict(S_core=int(s_core.sum()), M_proposal=int(m_prop.sum()), U=int(unknown.sum()),
                            total=int(obs.n_tracks), below_relative_cut=int((m_noise & ~m_prop).sum())),
                rule=dict(moving_span_ge="max(min_disp_m, k_sigma * sigma_track) and >= relative_span_fraction x "
                                         "p90 part span", min_disp_m=min_disp_m, k_sigma=k_sigma,
                          relative_span_fraction=relative_span_fraction, part_p90_span_m=part_span,
                          static="chi2/dof < static_chi2 and span < max(5 sigma, 5 mm)",
                          static_chi2_per_dof_lt=static_chi2, min_depth_anchors=min_3d,
                          span="2 * p90 |X(t) - median X(t)| over depth-anchored, non-edge observations"
                               + (" IN THE BASE FRAME" if base_rep.get("applied") else ""),
                          base_compensation=dict(enabled=base_compensation, min_excursion_m=base_min_excursion_m,
                                                 max_fraction_of_part=base_max_fraction,
                                                 applied=bool(base_rep.get("applied"))),
                          source="candidate independent, training times only"))


def per_camera_frame_coverage(obs: TrackObservations, support: dict) -> list:
    rows = []
    for ci, cid in enumerate(obs.camera_ids):
        for t in range(obs.frame_map.T):
            m = (obs.cam == ci) & (obs.time == t) & obs.has_3d
            tr = obs.track[m]
            rows.append(dict(camera=cid, time=t, n_obs_3d=int(m.sum()),
                             n_static_core=int(support["S_core"][tr].sum()),
                             n_moving_proposal=int(support["M_proposal"][tr].sum()),
                             n_unknown=int(support["U"][tr].sum()),
                             depth_edge_fraction=float(obs.depth_edge[(obs.cam == ci) & (obs.time == t)].mean())
                             if ((obs.cam == ci) & (obs.time == t)).any() else None))
    return rows


def second_rigid_group(tab: PointTable, moving, iv, min_fraction=0.25, min_tracks=8, seed=0) -> dict:
    """RANSAC on the outliers of the main interval fit: a second coherent rigid motion with substantial support
    indicates two moving parts, a moving base or tracks on the tool."""
    a, b = iv.frame_a, iv.frame_b
    idx, P, Q, sig = tab.pair(a, b, moving)
    if len(idx) < 2 * min_tracks or iv.inlier_tracks is None:
        return dict(status="NOT_TESTABLE")
    out_mask = ~np.isin(idx, iv.inlier_tracks)
    if out_mask.sum() < max(min_tracks, min_fraction * len(idx)):
        return dict(status="OK", second_group=False, n_outliers=int(out_mask.sum()), n=len(idx))
    rng = np.random.default_rng(seed)
    thr = max(0.01, 4 * float(np.median(sig)))
    rs = ransac_rigid(P[out_mask], Q[out_mask], thr, 300, rng, min_inliers=min_tracks)
    if rs is None:
        return dict(status="OK", second_group=False, n_outliers=int(out_mask.sum()), n=len(idx))
    R2, t2, inl2 = rs
    frac = float(inl2.sum() / len(idx))
    ncl = len(np.unique(spatial_clusters(P[out_mask][inl2])))
    d_rot = float(np.degrees(np.linalg.norm(log_so3(R2 @ iv.rotation_matrix.T))))
    Xc = P[out_mask][inl2].mean(0)
    d_tr = float(np.linalg.norm((R2 @ Xc + t2) - (iv.rotation_matrix @ Xc + iv.translation_vec_m)))
    found = frac >= min_fraction and ncl >= 3 and (d_tr > 3 * thr or d_rot > 3.0)
    return dict(status="OK", second_group=bool(found), fraction=frac, n_clusters=ncl,
                rotation_diff_deg=d_rot, motion_diff_at_group_m=d_tr, n=len(idx))


def base_motion(tab: PointTable, s_core, iv) -> dict:
    """Rigid motion of the static core over the same interval (should be identity)."""
    idx, P, Q, sig = tab.pair(iv.frame_a, iv.frame_b, s_core)
    if len(idx) < 8:
        return dict(status="NOT_TESTABLE", n=len(idx))
    R, t = kabsch(P, Q)
    c = P.mean(0)
    return dict(status="OK", n=len(idx), rotation_deg=float(np.degrees(np.linalg.norm(log_so3(R)))),
                centroid_motion_m=float(np.linalg.norm(R @ c + t - c)))


def tool_proximity(tab: PointTable, moving, robot: dict | None, radius_m=0.05) -> dict:
    """Fraction of moving-proposal 3D observations within ``radius_m`` of the measured tool shaft (TCP->EE).

    With ``robot['tool']`` (a ``tcp_support.ToolModel``) the test is tool OCCUPANCY (inside the capsule that starts one
    radius above the tip), so object points touched by the tip are not counted as tool."""
    if not robot or robot.get("p_tcp_w") is None:
        return dict(status="NO_ROBOT_DATA")
    if robot.get("tool") is not None:
        from .tcp_support import tool_distance
        tool = robot["tool"]
        p_tcp, p_ee = np.asarray(robot["p_tcp_w"], float), np.asarray(robot["p_ee_w"], float)
        inside, total = 0, 0
        for t in range(min(tab.T, len(p_tcp))):
            if not (np.isfinite(p_tcp[t]).all() and np.isfinite(p_ee[t]).all()):
                continue
            X = tab.X[t, moving]
            X = X[np.isfinite(X).all(1)]
            if len(X):
                inside += int((tool_distance(X, p_tcp[t], p_ee[t], tool) < tool.radius_m).sum())
                total += len(X)
        return dict(status="OK", radius_m=tool.radius_m, test="tool capsule occupancy", fraction_near_tool=float(
            inside / max(total, 1)), n_obs=total)
    p_tcp, p_ee = np.asarray(robot["p_tcp_w"], float), np.asarray(robot.get("p_ee_w", robot["p_tcp_w"]), float)
    near, total = 0, 0
    for t in range(min(tab.T, len(p_tcp))):
        if not np.isfinite(p_tcp[t]).all():
            continue
        X = tab.X[t, moving]
        X = X[np.isfinite(X).all(1)]
        if not len(X):
            continue
        a, b = p_tcp[t], p_ee[t]
        ab = b - a
        s = np.clip(((X - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        d = np.linalg.norm(X - (a + s[:, None] * ab), axis=1)
        near += int((d < radius_m).sum())
        total += len(X)
    return dict(status="OK", radius_m=radius_m, fraction_near_tool=float(near / max(total, 1)), n_obs=total)


def consistency_report(obs, tab: PointTable, support: dict, intervals, robot=None, thresholds=None) -> dict:
    cfg = dict(min_inlier_fraction=0.5, second_group_fraction=0.15, min_second_group_intervals=2,
               base_rotation_deg=1.0, base_motion_m=0.01, tool_fraction=0.2)
    cfg.update(thresholds or {})
    moving = support["M_proposal"]
    groups = [second_rigid_group(tab, moving, iv, cfg["second_group_fraction"]) if iv.status == "OK"
              else dict(status="NOT_TESTABLE") for iv in intervals]
    base = [base_motion(tab, support["S_core"], iv) for iv in intervals]
    inl = [iv.diagnostics.get("inlier_fraction") for iv in intervals if iv.status == "OK"]
    tool = tool_proximity(tab, moving, robot)
    n_second = sum(bool(g.get("second_group")) for g in groups)
    moving_base = [b for b in base if b.get("status") == "OK" and
                   (b["rotation_deg"] > cfg["base_rotation_deg"] or b["centroid_motion_m"] > cfg["base_motion_m"])]
    # spatial coverage of the moving proposal by interval inliers
    all_inl = np.unique(np.concatenate([iv.inlier_tracks for iv in intervals
                                        if iv.status == "OK" and iv.inlier_tracks is not None] or [np.zeros(0, int)]))
    cov = float(len(all_inl) / max(moving.sum(), 1))
    flags = []
    if inl and np.median(inl) < cfg["min_inlier_fraction"]:
        flags.append(f"median interval inlier fraction {np.median(inl):.2f} < {cfg['min_inlier_fraction']}: no single "
                     "rigid motion explains most of the moving support")
    if n_second >= cfg["min_second_group_intervals"]:
        flags.append(f"a second coherent rigid group (>= {cfg['second_group_fraction']:.0%} of moving tracks) "
                     f"in {n_second} intervals")
    if len(moving_base) >= 2:
        flags.append(f"static core moves in {len(moving_base)} intervals (base motion / calibration drift)")
    if tool.get("status") == "OK" and tool["fraction_near_tool"] > cfg["tool_fraction"]:
        flags.append(f"{tool['fraction_near_tool']:.0%} of moving observations within {tool['radius_m']} m of the tool")
    return dict(second_group_per_interval=groups, base_motion_per_interval=base, tool_proximity=tool,
                median_inlier_fraction=float(np.median(inl)) if inl else None,
                moving_proposal_inlier_coverage=cov, inconsistency_flags=flags,
                inconsistent=bool(flags), thresholds=cfg)
