"""Full-sequence exact-joint fitting with persistent support (spec 4.4 B-E, 9.3).

Parameters per hypothesis (gauge fixed): unit axis on S^2 via a 2-D local chart, revolute hinge
line position via a 2-D chart perpendicular to the axis, joint values ``q_t`` with
``q_ref = 0``, and one canonical anchor per material track. Physical cameras are constants.
The objective is the robust, whitened 2D-reprojection + depth-axis likelihood of
``visual_losses.whitened_residuals``, weighted by each track's moving responsibility.
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field

import numpy as np

from . import angle_branch as ab
from . import assignments as asg
from . import torch_lsq
from .candidates import Seed, interpolate_missing
from .observations import TrackObservations, depth_sigma
from .torch_lsq import VisionRows
from .rigid_kinematics import (apply_joint_inverse, hinge_gauge, normalize,
                               tangent_basis)
from .visual_losses import camera_stacks, whitened_residuals


@dataclass
class JointCandidate:
    kind: str                      # 'revolute' | 'prismatic'
    axis_w: np.ndarray             # [3] unit
    origin_w: np.ndarray | None    # [3] hinge-line point (closest to the moving support); None for prismatic
    q: np.ndarray                  # [T] rad (R) or m (P)
    q_valid: np.ndarray            # [T] True where q_t is constrained by observations (else interpolated)
    q_uncertainty: np.ndarray | None
    reference_time_index: int
    canonical_anchors_w: np.ndarray    # [N,3] NaN where not anchored
    moving_probability: np.ndarray     # [N] NaN = unknown/ineligible
    static_probability: np.ndarray
    outlier_probability: np.ndarray
    diagnostics: dict = field(default_factory=dict)

    @property
    def origin_convention(self) -> str:
        return ("point on hinge line closest to the moving-support centroid; location along the axis is a gauge"
                if self.kind == "revolute" else "N/A: a prismatic joint has no physical pivot")


# --------------------------------------------------------------------------- problem state
class Problem:
    """Candidate-independent quantities shared by every hypothesis (same observations, same noise)."""

    def __init__(self, obs: TrackObservations, calibs: dict, cfg, ref: int, use_depth=True):
        self.obs, self.calibs, self.cfg, self.ref = obs, calibs, cfg, ref
        self.noise = cfg.noise
        self.use_depth = use_depth
        self.K, self.T_CW = camera_stacks(obs, calibs)
        n2d, n3d = obs.per_track_counts()
        self.eligible = (n3d >= 1) & (n2d >= cfg.fit.min_track_observations)
        self.ineligible_reason = np.where(n3d < 1, "no_depth_anchor",
                                          np.where(n2d < cfg.fit.min_track_observations, "too_few_observations", ""))
        self.sigma_z = depth_sigma(np.nan_to_num(obs.z, nan=1.0), self.noise, obs.depth_edge, obs.depth_cos)
        self.ll_outlier = asg.track_sum(obs, asg.outlier_loglik(obs, self.noise, use_depth))
        X0 = self.first_3d_points()
        self.static_anchors = refine_anchors("static", None, None, np.zeros(obs.frame_map.T), X0, obs, self.K,
                                             self.T_CW, self.noise, self.eligible, use_depth=use_depth)
        self.ll_static = self.track_ll("static", None, None, np.zeros(obs.frame_map.T), self.static_anchors)

    def first_3d_points(self):
        obs = self.obs
        X = np.full((obs.n_tracks, 3), np.nan)
        h = np.flatnonzero(obs.has_3d)
        order = h[np.lexsort((obs.time[h], obs.track[h]))]
        first = np.unique(obs.track[order], return_index=True)
        X[first[0]] = obs.x_w[order[first[1]]]
        tfirst = np.full(obs.n_tracks, -1)
        tfirst[first[0]] = obs.time[order[first[1]]]
        self.first_time = tfirst
        return X

    def track_ll(self, kind, axis, origin, q, anchors):
        ok = self.eligible[self.obs.track]
        res = whitened_residuals(kind, axis, origin, q, np.nan_to_num(anchors), self.obs, self.K, self.T_CW, self.noise,
                                 obs_mask=ok, use_depth=self.use_depth)
        ll = asg.observation_loglik(res, self.noise.sigma_px, self.sigma_z, self.noise)
        return asg.track_sum(self.obs, ll, ok)


# --------------------------------------------------------------------------- anchors (per-track GN)
def refine_anchors(kind, axis, origin, q, X0, obs: TrackObservations, K, T_CW, noise, track_mask, iters=6,
                   use_depth=True):
    """Robust Gauss-Newton (Student-t IRLS) for each track's canonical anchor, joint fixed (GPU: torch_lsq)."""
    return torch_lsq.refine_anchors(kind, axis, origin, q, X0, obs, K, T_CW, noise, track_mask, iters=iters,
                                    use_depth=use_depth)


def initial_moving_anchors(problem: Problem, kind, axis, origin, q):
    X = problem.first_3d_points()
    ok = np.isfinite(X).all(1)
    tf = problem.first_time
    X[ok] = apply_joint_inverse(kind, axis, origin, q[tf[ok]], X[ok])
    return X


# --------------------------------------------------------------------------- global least squares
class _Layout:
    def __init__(self, kind, axis0, origin0, q, free_q, fit_tracks, center):
        self.kind = kind
        self.axis0 = normalize(axis0)
        self.e1, self.e2 = tangent_basis(self.axis0)
        self.center = center
        self.origin0 = hinge_gauge(self.axis0, origin0, center) if kind == "revolute" else None
        self.q0 = q.copy()
        self.free_q = np.flatnonzero(free_q)
        self.fit_tracks = fit_tracks
        self.n_joint = 4 if kind == "revolute" else 2
        self.n_q = len(self.free_q)
        self.n_global = self.n_joint + self.n_q
        self.track_col = -np.ones(int(fit_tracks.max()) + 1 if len(fit_tracks) else 1, int)
        self.track_col[fit_tracks] = self.n_global + 3 * np.arange(len(fit_tracks))

    def pack(self, X):
        return np.concatenate([np.zeros(self.n_joint), self.q0[self.free_q], X[self.fit_tracks].ravel()])

    def unpack(self, p):
        a = normalize(self.axis0 + p[0] * self.e1 + p[1] * self.e2)
        o = None
        if self.kind == "revolute":
            o = self.origin0 + p[2] * self.e1 + p[3] * self.e2
        q = self.q0.copy()
        q[self.free_q] = p[self.n_joint:self.n_global]
        X = p[self.n_global:].reshape(-1, 3)
        return a, o, q, X


def fit_geometry(kind, axis0, origin0, q0, anchors, fit_tracks, weights, problem: Problem, max_nfev=None, extra=None):
    """Robust sparse least squares over (axis, hinge, q, anchors of ``fit_tracks``).

    ``extra`` (Stage E, optional): object with ``residuals(kind, axis, origin, q) -> [k]`` already
    whitened, and ``row_times`` [k] (model time each row depends on through q; -1 = joint params
    only). Rows are appended to the vision residuals; their Jacobian pattern covers the joint
    parameters and the q column of their time. Vision rows are unchanged."""
    obs, cfg, noise = problem.obs, problem.cfg, problem.noise
    T = obs.frame_map.T
    in_fit = np.zeros(obs.n_tracks, bool)
    in_fit[fit_tracks] = True
    sel = np.flatnonzero(in_fit[obs.track] & obs.uv_valid)
    observed_t = np.zeros(T, bool)
    observed_t[np.unique(obs.time[sel])] = True
    free_q = observed_t.copy()
    free_q[problem.ref] = False
    q_init = q0.copy()
    q_init[problem.ref] = 0.0
    ts = obs.frame_map.timestamp_s
    anchors_t = observed_t | (np.arange(T) == problem.ref)
    plan, seed_branch = None, None
    if kind == "revolute":
        # one continuous angle from the start: lift the initial q on the observed frames from q(ref) = 0 and fill the
        # others along the shortest arc (the same map the objective applies), so no seed sample sits on another branch
        if not np.isfinite(q_init[anchors_t]).all():
            raise ValueError("non-finite initial q at an observed frame")
        q_init, L0, _ = ab.lift_and_interpolate(q_init, anchors_t, ts, problem.ref)
        q_init[problem.ref] = 0.0
        plan = ab.interpolation_plan(anchors_t, ts)
        seed_branch = dict(status=L0.status, n_corrected=L0.diagnostics["n_corrected"],
                           turns=L0.diagnostics["turns_nonzero"])
    center = np.nanmedian(anchors[fit_tracks], 0)
    L = _Layout(kind, axis0, origin0 if origin0 is not None else center, q_init, free_q, fit_tracks, center)
    tr, t, cam = obs.track[sel], obs.time[sel], obs.cam[sel]
    dz = (obs.depth_valid[sel] & obs.mask_valid[sel] & np.isfinite(obs.z[sel])) if problem.use_depth else np.zeros(len(sel), bool)
    sz = problem.sigma_z[sel]
    sw = np.sqrt(np.clip(weights[tr], 0, 1))
    uv_scale = None if getattr(obs, "uv_sigma_scale", None) is None else obs.uv_sigma_scale[sel]
    uv_obs = obs.uv[sel]
    z_obs = np.nan_to_num(obs.z[sel])
    use_prior = cfg.fit.enable_temporal_prior and T >= 3
    n_prior = T - 2 if use_prior else 0

    n_uv, n_z = 2 * len(sel), int(dz.sum())
    n_extra = 0
    if extra is not None:
        n_extra = len(np.asarray(extra.row_times, int))
        deps = getattr(extra, "row_q_deps", None)
        if deps is not None and len(deps) != n_extra:
            raise ValueError("extra.row_q_deps must list the q dependencies of every extra row")
    n_rows = n_uv + n_z + n_prior + n_extra
    n_cols = L.n_global + 3 * len(fit_tracks)
    Tc = problem.T_CW[cam]
    rows = VisionRows(kind=kind, axis0=L.axis0, e1=L.e1, e2=L.e2, origin0=L.origin0, q0=L.q0, free_q=L.free_q,
                      k=(L.track_col[tr] - L.n_global) // 3, t=t, R_cw=Tc[:, :3, :3], t_cw=Tc[:, :3, 3],
                      Kc=problem.K[cam], uv_obs=uv_obs, z_obs=z_obs, dz=dz, sz=sz, sw=sw, uv_scale=uv_scale,
                      sigma_px=noise.sigma_px, timestamps=ts,
                      prior_sigma=cfg.fit.temporal_sigma_qacc if use_prior else None, interp=plan)
    t0 = time.time()
    budget = max_nfev or cfg.fit.least_squares_max_nfev
    res = torch_lsq.solve(rows, anchors[fit_tracks], cfg.fit.robust_loss, cfg.fit.robust_f_scale, budget, extra=extra)
    A_, B_, D_ = res.A, res.B, res.D
    branch = None
    if kind == "revolute":
        res, rows, L, (A_, B_, D_), branch = _accept_revolute_branch(res, rows, L, anchors, fit_tracks, problem, extra,
                                                                     anchors_t, plan, budget, seed_branch)
        a, o, _, X = L.unpack(res.x)
        q = branch.pop("_q")
    else:
        a, o, q, X = L.unpack(res.x)
    if kind == "revolute":
        o = hinge_gauge(a, o, np.nanmedian(X, 0))
    anchors_out = anchors.copy()
    anchors_out[fit_tracks] = X
    cov = marginal_covariance(A_, B_, D_, L)
    q_unc = np.full(T, np.nan)
    q_unc[problem.ref] = 0.0
    if cov.get("cov") is not None:
        q_unc[L.free_q] = np.sqrt(np.clip(np.diag(cov["cov"])[L.n_joint:L.n_global], 0, None))
    if kind != "revolute":
        q = interpolate_missing(q, observed_t | (np.arange(T) == problem.ref), ts)
    info = dict(cost=float(res.cost), nfev=int(res.nfev), status=int(res.status), message=str(res.message),
                n_residuals=int(n_rows), n_params=int(n_cols), n_fit_tracks=int(len(fit_tracks)), n_extra_rows=int(n_extra),
                runtime_s=round(time.time() - t0, 3), observed_times=observed_t.tolist(),
                solver=res.solver, device=res.device)
    if branch is not None:
        info["revolute_branch"] = branch
        info["q_uncertainty_note"] = ("sigma on visually constrained times only (Schur marginal of the accepted "
                                      "solution); interpolated / extrapolated times carry NaN, never a measured sigma")
    info.update({k: v for k, v in cov.items() if k != "cov"})
    return a, o, q, anchors_out, q_unc, observed_t, info


def _accept_revolute_branch(res, rows, L, anchors, fit_tracks, problem, extra, anchors_t, plan, budget, seed_branch,
                            rel_tol=1e-9):
    """Lift the solver's own trajectory onto one continuous branch and verify that the lifted state IS the solution
    (same objective terms, same prior residuals, same poses at every timestamp); re-linearise there for the covariance.
    On an objective mismatch the fit is re-solved ONCE from the lifted state within the same nfev budget
    (BRANCH_OBJECTIVE_MISMATCH -> BRANCH_REFINEMENT_FAILED if it persists; reported, never hidden)."""
    cfg = problem.cfg
    loss, fs = cfg.fit.robust_loss, cfg.fit.robust_f_scale
    ts = problem.obs.frame_map.timestamp_s
    ref, nj, ng = problem.ref, L.n_joint, L.n_global
    resolves, extra_nfev, first_mismatch = 0, 0, None
    while True:
        q_solver = np.asarray(res.q_full, float)
        lift = ab.revolute_lift(q_solver, anchors_t, ts, ref)
        q_lift = ab.apply_plan(np.where(anchors_t, lift.q, 0.0), plan, "revolute")
        q_lift[ref] = 0.0
        pose_gap = float(np.max(np.abs(ab.circular_delta(q_lift, q_solver))))
        x_lift = res.x.copy()
        x_lift[nj:ng] = q_lift[L.free_q]
        rows_l = dataclasses.replace(rows, q0=q_lift)
        ev_s = torch_lsq.objective_terms(rows, res.x, loss, fs, extra)
        ev_l = torch_lsq.objective_terms(rows_l, x_lift, loss, fs, extra)
        tol = rel_tol * max(1.0, abs(ev_s["cost"]))
        pr_s, pr_l = ev_s["prior_residuals"], ev_l["prior_residuals"]
        parity = dict(solver_cost=float(res.cost), solver_state_cost=ev_s["cost"], lifted_cost=ev_l["cost"],
                      solver_prior_cost=ev_s["cost_prior"], lifted_prior_cost=ev_l["cost_prior"],
                      solver_vision_cost=ev_s["cost_vision"], lifted_vision_cost=ev_l["cost_vision"],
                      solver_extra_cost=ev_s["cost_extra"], lifted_extra_cost=ev_l["cost_extra"],
                      abs_cost_difference=abs(ev_l["cost"] - ev_s["cost"]), tolerance=tol,
                      pose_parity_max_rad=pose_gap,
                      max_abs_prior_residual_difference=float(np.max(np.abs(pr_l - pr_s))) if len(pr_s) else 0.0)
        ok = parity["abs_cost_difference"] <= tol and pose_gap <= 1e-9
        if ok or resolves >= 1:
            break
        first_mismatch = dict(parity)
        resolves += 1                       # the objective changed under the lift: re-solve from the lifted state
        res = torch_lsq.solve(rows_l, res.x[ng:].reshape(-1, 3), loss, fs, budget, extra=extra, p0=res.x[:nj])
        rows, extra_nfev = rows_l, extra_nfev + int(res.nfev)
    status = "ACCEPTED" if ok else "BRANCH_REFINEMENT_FAILED"
    corrected = bool(np.any(lift.turns[anchors_t] != 0))
    blocks = (res.A, res.B, res.D)
    cov_check = dict(recomputed=False, reason="no integer turn removed: the solver's blocks are at the accepted state")
    if corrected:
        # accepted coordinates = solver's + integer turns: the blocks are recomputed AT the accepted state (an exact
        # gauge symmetry away from +-pi -- checked numerically, not assumed)
        ev = torch_lsq.solve(dataclasses.replace(rows, q0=q_lift), res.x[ng:].reshape(-1, 3), loss, fs, 1,
                             extra=extra, p0=res.x[:nj])
        diff = max(float(np.max(np.abs(ev.A - res.A))), float(np.max(np.abs(ev.B - res.B))),
                   float(np.max(np.abs(ev.D - res.D))))
        cov_check = dict(recomputed=True, max_abs_block_difference=diff,
                         relative=diff / max(1.0, float(np.max(np.abs(res.A)))), recomputed_cost=float(ev.cost))
        blocks = (ev.A, ev.B, ev.D)
    L.q0 = q_lift.copy()
    res = torch_lsq.TorchLSQResult(**{**res.__dict__, "q_full": q_lift,
                                      "x": np.concatenate([res.x[:nj], q_lift[L.free_q], res.x[ng:]])})
    fk = np.full(len(q_lift), "observed", dtype="U12")
    fk[plan["miss"]] = plan["kind"]
    diag = ab.branch_diagnostics(q_solver, q_lift, anchors_t, ts, ref)
    branch = dict(algorithm=ab.ALGORITHM_VERSION, status=status, winding=lift.status,
                  winding_certified=bool(lift.status == "CONTINUOUS" and status == "ACCEPTED"),
                  seed=seed_branch, solver_turns=diag["integer_turns"],
                  n_solver_samples_corrected=diag["n_samples_corrected"],
                  max_abs_solver_step_rad=diag["max_abs_raw_step_rad"],
                  max_abs_lifted_step_rad=diag["max_abs_lifted_step_rad"],
                  ambiguous_gaps=lift.diagnostics["ambiguous_gaps"],
                  speed_bound_rad_s=lift.diagnostics["speed_bound_rad_s"],
                  reference_gauge=dict(index=int(ref), value=float(q_lift[ref])),
                  objective_parity=parity, first_mismatch=first_mismatch, covariance=cov_check, resolves=resolves,
                  extra_nfev=extra_nfev, n_interpolated=int(np.sum(fk == "interpolated")),
                  n_extrapolated=int(np.sum(fk == "extrapolated")), frame_kind=fk.tolist(), _q=q_lift)
    return res, dataclasses.replace(rows, q0=q_lift), L, blocks, branch


def marginal_covariance(A, B, D, L: _Layout):
    """Gauss-Newton covariance of (axis chart, hinge chart, q) after eliminating anchors (Schur); A = Jg'Jg,
    B = Jg'Jx [g,K,3], D = per-anchor Jx'Jx [K,3,3] of the robust-scaled Jacobian at the solution."""
    try:
        g = L.n_global
        Dinv_blocks = np.linalg.pinv(D + np.eye(3)[None] * 1e-12)
        BDinv = np.einsum("gni,nij->gnj", B, Dinv_blocks).reshape(g, -1)
        Sm = A - BDinv @ B.reshape(g, -1).T
        sv = np.linalg.svd(Sm, compute_uv=False)
        cov = np.linalg.pinv(Sm, rcond=1e-12)
        out = dict(cov=cov, schur_singular_values=sv.tolist(),
                   schur_condition=float(sv[0] / max(sv[-1], 1e-300)),
                   axis_sigma_deg=float(np.degrees(np.sqrt(max(cov[0, 0] + cov[1, 1], 0)))))
        if L.kind == "revolute":
            out["hinge_line_sigma_m"] = float(np.sqrt(max(cov[2, 2] + cov[3, 3], 0)))
        return out
    except Exception as exc:  # covariance is a diagnostic; never abort a fit for it
        return dict(cov=None, covariance_error=repr(exc))


# --------------------------------------------------------------------------- EM driver
def _select_fit_tracks(problem: Problem, post_m, rng):
    cfg = problem.cfg.fit
    obs = problem.obs
    cand = np.flatnonzero(problem.eligible & (np.nan_to_num(post_m) >= cfg.responsibility_floor))
    chosen = []
    for ci in range(len(obs.camera_ids)):
        c = cand[obs.track_camera[cand] == ci]
        if len(c) > cfg.max_tracks_per_camera:
            p = post_m[c] / post_m[c].sum()
            c = np.sort(rng.choice(c, cfg.max_tracks_per_camera, replace=False, p=p))
        chosen.append(c)
    return np.concatenate(chosen) if chosen else np.zeros(0, int)


def fit_hypothesis(problem: Problem, seed: Seed, em_iterations=None, max_nfev=None, log=None) -> tuple:
    """EM-like alternation for one seed; returns (JointCandidate, training mixture NLL)."""
    cfg = problem.cfg
    obs = problem.obs
    rng = np.random.default_rng(cfg.fit.seed)
    kind = seed.kind
    a, o, q = normalize(seed.axis), seed.origin, seed.q.copy()
    q[problem.ref] = 0.0
    em_branch = dict(algorithm=ab.ALGORITHM_VERSION, iterations=[])
    if kind == "revolute":
        # normalise the seed BEFORE the first anchor inversion / E-step: one continuous angle from q(ref) = 0
        ts = obs.frame_map.timestamp_s
        seen = np.asarray(seed.q_observed, bool) & np.isfinite(q)
        if not seen.any():
            seen = np.isfinite(q)
        q, L0, _ = ab.lift_and_interpolate(q, seen, ts, problem.ref)
        q[problem.ref] = 0.0
        em_branch["seed"] = dict(status=L0.status, n_corrected=L0.diagnostics["n_corrected"],
                                 turns=L0.diagnostics["turns_nonzero"])
    X = initial_moving_anchors(problem, kind, a, o, q)
    priors = np.array([1 - cfg.fit.prior_moving - cfg.fit.prior_outlier, cfg.fit.prior_moving, cfg.fit.prior_outlier])
    history = []
    q_unc, observed_t, info = None, np.ones(len(q), bool), {}
    initial_moving = None
    for it in range(em_iterations or cfg.fit.em_iterations):
        X = refine_anchors(kind, a, o, q, X, obs, problem.K, problem.T_CW, problem.noise, problem.eligible,
                           use_depth=problem.use_depth)
        ll_m = problem.track_ll(kind, a, o, q, X)
        post = asg.responsibilities(problem.ll_static, ll_m, problem.ll_outlier, priors, problem.eligible)
        priors = asg.update_priors(post, problem.eligible)
        if initial_moving is None:
            initial_moving = post[:, 1] > 0.5
        fit_tracks = _select_fit_tracks(problem, post[:, 1], rng)
        if len(fit_tracks) < cfg.fit.min_moving_tracks:
            history.append(dict(iteration=it, status="insufficient_moving_support", n_fit=int(len(fit_tracks))))
            break
        q_prev = q.copy()
        a, o, q, X, q_unc, observed_t, info = fit_geometry(kind, a, o, q, X, fit_tracks, post[:, 1], problem,
                                                           max_nfev=max_nfev)
        if kind == "revolute":
            # the M-step lifts from q(ref) = 0 by continuity; a jump > pi against the previous iterate would be a new
            # winding introduced between iterations (reported, never silently accepted)
            jump = np.abs(q - q_prev)
            rb = info.get("revolute_branch") or {}
            em_branch["iterations"].append(dict(iteration=it, status=rb.get("status"), winding=rb.get("winding"),
                                                solver_turns=rb.get("solver_turns"),
                                                max_abs_change_vs_previous_rad=float(np.max(jump)),
                                                winding_changed_frames=np.flatnonzero(jump > np.pi).tolist()))
        nll = asg.mixture_nll(problem.ll_static, ll_m, problem.ll_outlier, priors, problem.eligible).sum()
        history.append(dict(iteration=it, n_fit=int(len(fit_tracks)), priors=priors.tolist(), nll_before_m=float(nll),
                            ls_cost=info["cost"], nfev=info["nfev"]))
        if log:
            log(f"    [{kind}] EM {it}: fit {len(fit_tracks)} tracks, cost {info['cost']:.1f}, priors {np.round(priors, 3)}")
    X = refine_anchors(kind, a, o, q, X, obs, problem.K, problem.T_CW, problem.noise, problem.eligible,
                       use_depth=problem.use_depth)
    ll_m = problem.track_ll(kind, a, o, q, X)
    post = asg.responsibilities(problem.ll_static, ll_m, problem.ll_outlier, priors, problem.eligible)
    nll = float(asg.mixture_nll(problem.ll_static, ll_m, problem.ll_outlier, priors, problem.eligible).sum())
    final_moving = np.nan_to_num(post[:, 1]) > 0.5
    X_out = np.where(problem.eligible[:, None], X, np.nan)
    cand = JointCandidate(kind, a, o, q, observed_t, q_unc, problem.ref, X_out, post[:, 1], post[:, 0], post[:, 2],
                          diagnostics=dict(seed=seed.diagnostics, em_history=history, final_ls=info,
                                           revolute_branch=_branch_summary(em_branch, info) if kind == "revolute"
                                           else None,
                                           priors=priors.tolist(), training_nll=nll,
                                           n_moving=int(final_moving.sum()),
                                           n_moving_gained_vs_first_estep=int((final_moving & ~initial_moving).sum()),
                                           n_moving_lost_vs_first_estep=int((~final_moving & initial_moving).sum())))
    cand._ll_moving = ll_m  # cached for model selection (not serialized)
    return cand, nll


def _branch_summary(em_branch, info) -> dict:
    """Compact ``revolute_branch`` provenance of a fitted candidate (exports / authority)."""
    rb = dict(info.get("revolute_branch") or {})
    rb.pop("frame_kind", None)
    changed = [i for i in em_branch["iterations"] if i["winding_changed_frames"]]
    rb.update(em=dict(seed=em_branch.get("seed"), iterations=em_branch["iterations"],
                      winding_changed_between_iterations=bool(changed)),
              contract_sha256=ab.contract_sha256())
    if changed:
        rb["winding_certified"] = False
        rb["status"] = rb.get("status") if rb.get("status") != "ACCEPTED" else "EM_WINDING_CHANGED"
    return rb
