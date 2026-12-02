"""One shared representation of a revolute joint coordinate: angular phase (SO(2), periodic) versus the physical
continuous trajectory (its lift to the real line).

``R(q) = R(q + 2 pi k)``: a revolute pose cannot tell an integer number of turns apart, but finite differences of raw
``q`` can (a single sample on another branch becomes a +-2 pi / dt velocity impulse). Every consumer of a revolute
``q(t)`` (the optimiser's temporal prior, missing-frame interpolation, the EM loop, exports, the frozen-joint extension
and the authority contract) uses the functions below so that all of them see the SAME continuous angle.

Contract
* ``wrap_pi(x) = atan2(sin x, cos x)`` in (-pi, pi]; ``circular_delta(q1, q0) = wrap_pi(q1 - q0)``.
* The lift is built on consecutive OBSERVED times (sorted, strictly increasing timestamps) from the reference time
  ``q(ref) = 0`` (coordinate gauge, never moved; only integer multiples of 2 pi are ever removed from a sample).
* Every sample keeps its pose: ``q_lift[i] = q[i] + 2 pi k_i`` with integer ``k_i`` (reported per sample).
* A step between consecutive observed samples is AMBIGUOUS when hidden turns cannot be excluded:
  - its principal increment is within ``boundary_margin`` of +-pi (the branch flips with noise), or
  - the gap is long enough that the angular speed seen on the regularly sampled steps (x ``speed_safety``) could have
    covered the other way round: ``v_bound * dt >= 2 pi - |delta|``.
  The working reconstruction then takes the shortest arc (the minimum-motion lift), and the trajectory is flagged
  ``AMBIGUOUS_WINDING``: its velocities / accelerations must not be certified or used as dynamics ground truth.
* Missing frames are interpolated along the shortest arc between their bracketing observed samples with the actual time
  fraction; outside the observed span the nearest observed value is held and the frame is reported as extrapolated.
  ``interpolation_plan`` is shared by the NumPy output and the in-solver torch map (``torch_lsq``), so both produce the
  same SO(2) trajectory.

Pure functions only (no I/O); NumPy, with torch counterparts where the optimiser needs them.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ALGORITHM_VERSION = "forceartgs.revolute_branch/1"
TWO_PI = 2.0 * math.pi
DEFAULTS = dict(boundary_margin_rad=1e-3, boundary_sigma_k=3.0, speed_safety=3.0, regular_gap_factor=1.5)
# files whose behaviour defines a revolute q(t) (contract hash -> cache invalidation of q-dependent outputs)
CONTRACT_FILES = ("angle_branch.py", "torch_lsq.py", "geometry_fit.py", "candidates.py", "frozen_joint_extension.py",
                  "integration_contract.py", "tcp_contact.py")


class BranchInputError(ValueError):
    """Inputs on which no lift is defined (non-monotone / duplicate / non-finite times, non-finite observed q)."""


# --------------------------------------------------------------------------- principal values
def wrap_pi(x):
    """Principal angle in (-pi, pi] (NumPy). ``atan2(sin x, cos x)``."""
    x = np.asarray(x, float)
    return np.arctan2(np.sin(x), np.cos(x))


def circular_delta(q1, q0):
    """Shortest signed angular increment from q0 to q1."""
    return wrap_pi(np.asarray(q1, float) - np.asarray(q0, float))


def wrap_pi_torch(x):
    """Differentiable principal angle for torch tensors (no detach / rounding in the graph; derivative 1 a.e.)."""
    import torch
    return torch.atan2(torch.sin(x), torch.cos(x))


# --------------------------------------------------------------------------- input checks
def check_timestamps(timestamps) -> np.ndarray:
    ts = np.asarray(timestamps, float)
    if ts.ndim != 1:
        raise BranchInputError("timestamps must be one-dimensional")
    if not np.isfinite(ts).all():
        raise BranchInputError(f"non-finite timestamps at indices {np.flatnonzero(~np.isfinite(ts))[:10].tolist()}")
    if len(ts) > 1 and np.any(np.diff(ts) <= 0):
        bad = np.flatnonzero(np.diff(ts) <= 0)
        raise BranchInputError(f"timestamps must be strictly increasing (duplicate / non-monotone after indices "
                               f"{bad[:10].tolist()}); sort the data by time before lifting")
    return ts


def _anchors(q, observed, ref):
    q = np.asarray(q, float)
    a = np.asarray(observed, bool).copy()
    if a.shape != q.shape:
        raise BranchInputError("observed mask and q must have the same length")
    if ref is not None:
        if not 0 <= int(ref) < len(q):
            raise BranchInputError("reference index out of range")
        a[int(ref)] = True
    bad = np.flatnonzero(a & ~np.isfinite(q))
    if len(bad):
        raise BranchInputError(f"non-finite q at observed indices {bad[:10].tolist()} (never coerced to 0: mark them "
                               "unobserved)")
    return a


# --------------------------------------------------------------------------- lift
@dataclass
class BranchLift:
    q: np.ndarray                 # [T] lifted on anchors; NaN elsewhere (see ``interpolate``)
    turns: np.ndarray             # [T] int: q_lift = q_raw + 2 pi turns on anchors (0 elsewhere)
    anchors: np.ndarray           # [T] bool: observed samples (+ the reference)
    status: str                   # CONTINUOUS | AMBIGUOUS_WINDING | INSUFFICIENT_DATA
    diagnostics: dict = field(default_factory=dict)


def _speed_bound(t_a, steps_abs, dts, cfg):
    """Angular speed that a gap must be compared with: speed_safety x the largest speed seen on regularly sampled
    steps (dt <= regular_gap_factor x median dt). None when no regular step exists."""
    if not len(dts):
        return None, None
    med = float(np.median(dts))
    reg = dts <= cfg["regular_gap_factor"] * med
    if not reg.any():
        return None, med
    return cfg["speed_safety"] * float(np.max(steps_abs[reg] / dts[reg])), med


def revolute_lift(q, observed, timestamps, ref, *, q_sigma=None, seed_value=0.0, cfg=None) -> BranchLift:
    """Continuous lift of a revolute trajectory on its observed samples (module docstring). ``ref`` is the sample whose
    lifted value is the 2 pi-representative nearest ``seed_value`` (0: the coordinate gauge q(ref) = 0)."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    ts = check_timestamps(timestamps)
    q = np.asarray(q, float)
    if len(q) != len(ts):
        raise BranchInputError("q and timestamps must have the same length")
    anc = _anchors(q, observed, ref)
    T = len(q)
    out = np.full(T, np.nan)
    turns = np.zeros(T, int)
    idx = np.flatnonzero(anc)
    diag = dict(algorithm=ALGORITHM_VERSION, settings=cfg, n_samples=int(T), n_observed=int(len(idx)),
                reference_index=None if ref is None else int(ref))
    if len(idx) == 0:
        return BranchLift(out, turns, anc, "INSUFFICIENT_DATA", dict(diag, reason="no observed sample"))
    r = int(ref) if ref is not None else int(idx[0])
    k_r = int(np.round((seed_value - q[r]) / TWO_PI))
    turns[r] = k_r
    out[r] = q[r] + TWO_PI * k_r
    raw_d = circular_delta(q[idx[1:]], q[idx[:-1]])
    dts = np.diff(ts[idx])
    v_bound, med_dt = _speed_bound(ts, np.abs(raw_d), dts, cfg)
    pos = int(np.flatnonzero(idx == r)[0])
    order = list(range(pos + 1, len(idx))) + list(range(pos - 1, -1, -1))
    for j in order:
        prev = j - 1 if j > pos else j + 1
        i, p = int(idx[j]), int(idx[prev])
        lifted = out[p] + circular_delta(q[i], q[p])
        k = int(np.round((lifted - q[i]) / TWO_PI))
        turns[i] = k
        out[i] = q[i] + TWO_PI * k
    ambiguous = []
    for s, (a, b) in enumerate(zip(idx[:-1], idx[1:])):
        d = float(raw_d[s])
        dt = float(dts[s])
        margin = cfg["boundary_margin_rad"]
        if q_sigma is not None:
            sa, sb = np.asarray(q_sigma, float)[[a, b]]
            if np.isfinite(sa) and np.isfinite(sb):
                margin = max(margin, cfg["boundary_sigma_k"] * float(np.hypot(sa, sb)))
        reasons = []
        if abs(d) >= math.pi - margin:
            reasons.append(f"principal increment {d:+.4f} rad within {margin:.3g} rad of +-pi")
        if v_bound is not None and v_bound * dt >= TWO_PI - abs(d):
            reasons.append(f"gap {dt:.4g} s x speed bound {v_bound:.4g} rad/s >= {TWO_PI - abs(d):.4f} rad (a hidden "
                           "turn the other way cannot be excluded)")
        if reasons:
            ambiguous.append(dict(index_a=int(a), index_b=int(b), t_a=float(ts[a]), t_b=float(ts[b]), dt_s=dt,
                                  principal_delta_rad=d, reasons=reasons))
    status = "AMBIGUOUS_WINDING" if ambiguous else "CONTINUOUS"
    lifted_d = np.diff(out[idx])
    diag.update(turns_nonzero={int(i): int(turns[i]) for i in idx if turns[i] != 0},
                n_corrected=int(np.sum(turns[idx] != 0)),
                max_abs_raw_step_rad=float(np.max(np.abs(np.diff(q[idx])))) if len(idx) > 1 else 0.0,
                max_abs_lifted_step_rad=float(np.max(np.abs(lifted_d))) if len(lifted_d) else 0.0,
                median_dt_s=med_dt, speed_bound_rad_s=v_bound, ambiguous_gaps=ambiguous,
                gauge_value=float(out[r]), total_travel_rad=float(np.sum(np.abs(lifted_d))) if len(lifted_d) else 0.0)
    return BranchLift(out, turns, anc, status, diag)


# --------------------------------------------------------------------------- interpolation
def interpolation_plan(anchors, timestamps):
    """For every non-anchor time: (index, bracketing anchor a, anchor b, time fraction alpha, kind) with kind in
    {interpolated, extrapolated}. Outside the anchor span a = b = nearest anchor, alpha = 0 (hold)."""
    ts = check_timestamps(timestamps)
    anc = np.asarray(anchors, bool)
    idx = np.flatnonzero(anc)
    miss = np.flatnonzero(~anc)
    if len(idx) == 0:
        raise BranchInputError("no observed (anchor) sample to interpolate from")
    pos = np.searchsorted(idx, miss)
    a = idx[np.clip(pos - 1, 0, len(idx) - 1)]
    b = idx[np.clip(pos, 0, len(idx) - 1)]
    before, after = pos == 0, pos == len(idx)
    a = np.where(before, idx[0], a)
    b = np.where(after, idx[-1], np.where(before, idx[0], b))
    a = np.where(after, idx[-1], a)
    span = ts[b] - ts[a]
    alpha = np.where(span > 0, (ts[miss] - ts[a]) / np.where(span > 0, span, 1.0), 0.0)
    kind = np.where(before | after, "extrapolated", "interpolated")
    return dict(miss=miss.astype(np.int64), a=a.astype(np.int64), b=b.astype(np.int64), alpha=alpha, kind=kind)


def apply_plan(q, plan, kind="revolute"):
    """NumPy twin of the in-solver map: q[m] = q[a] + alpha * wrap(q[b] - q[a]) (revolute) / linear (prismatic)."""
    q = np.asarray(q, float).copy()
    m, a, b, al = plan["miss"], plan["a"], plan["b"], plan["alpha"]
    if len(m):
        d = circular_delta(q[b], q[a]) if kind == "revolute" else q[b] - q[a]
        q[m] = q[a] + al * d
    return q


def revolute_interpolate(q_observed, observed, timestamps, ref=None):
    """Fill non-observed samples along the shortest arc; returns (q, frame_kind) with frame_kind in
    {observed, interpolated, extrapolated}. ``q_observed`` must already be lifted on the observed samples."""
    anc = np.asarray(observed, bool).copy()
    if ref is not None:
        anc[int(ref)] = True
    plan = interpolation_plan(anc, timestamps)
    q = apply_plan(np.where(anc, np.asarray(q_observed, float), 0.0), plan, "revolute")
    fk = np.full(len(anc), "observed", dtype="U12")
    fk[plan["miss"]] = plan["kind"]
    return q, fk


def lift_and_interpolate(q, observed, timestamps, ref, *, q_sigma=None, cfg=None):
    """Lift on the observed samples, then interpolate the rest. Returns (q_full, BranchLift, frame_kind)."""
    L = revolute_lift(q, observed, timestamps, ref, q_sigma=q_sigma, cfg=cfg)
    if L.status == "INSUFFICIENT_DATA":
        return np.asarray(q, float).copy(), L, np.full(len(q), "unobserved", dtype="U12")
    qf, fk = revolute_interpolate(L.q, L.anchors, timestamps)
    return qf, L, fk


def branch_diagnostics(q_raw, q_lift, observed, timestamps, ref) -> dict:
    """Pose invariance and continuity of a lifted trajectory against its raw source."""
    qr, ql = np.asarray(q_raw, float), np.asarray(q_lift, float)
    obs = np.asarray(observed, bool).copy()
    obs[int(ref)] = True
    fin = obs & np.isfinite(qr) & np.isfinite(ql)
    k = np.round((ql[fin] - qr[fin]) / TWO_PI)
    ts = np.asarray(timestamps, float)
    i = np.flatnonzero(fin)
    raw_steps = np.abs(np.diff(qr[i])) if len(i) > 1 else np.zeros(0)
    lift_steps = np.abs(np.diff(ql[i])) if len(i) > 1 else np.zeros(0)
    return dict(n_samples_corrected=int(np.sum(k != 0)), integer_turns={int(t): int(v) for t, v in zip(i, k) if v},
                pose_invariance_max_rad=float(np.max(np.abs(circular_delta(ql[fin], qr[fin])))) if fin.any() else 0.0,
                integer_residual_max=float(np.max(np.abs((ql[fin] - qr[fin]) / TWO_PI - k))) if fin.any() else 0.0,
                max_abs_raw_step_rad=float(raw_steps.max()) if len(raw_steps) else 0.0,
                max_abs_lifted_step_rad=float(lift_steps.max()) if len(lift_steps) else 0.0,
                reference_value=float(ql[int(ref)]), n_timestamps=int(len(ts)))


# --------------------------------------------------------------------------- rates
def angular_rate(q, timestamps):
    """Non-uniform 3-point derivative of a revolute q using circular increments around each sample (branch
    invariant; equals ``tcp_contact.joint_rate`` on a continuous lift). NaN where a neighbour is missing."""
    q = np.asarray(q, float)
    t = np.asarray(timestamps, float)
    T = len(t)
    v = np.full(T, np.nan)
    for i in range(T):
        if 0 < i < T - 1 and np.isfinite(q[[i - 1, i, i + 1]]).all():
            h1, h2 = t[i] - t[i - 1], t[i + 1] - t[i]
            dm, dp = circular_delta(q[i], q[i - 1]), circular_delta(q[i + 1], q[i])
            # p[i-1] = p[i] - dm, p[i+1] = p[i] + dp in the 3-point stencil (the p[i] terms cancel)
            v[i] = h2 / (h1 * (h1 + h2)) * dm + h1 / (h2 * (h1 + h2)) * dp
        elif i == 0 and T > 1 and np.isfinite(q[[0, 1]]).all():
            v[i] = circular_delta(q[1], q[0]) / (t[1] - t[0])
        elif i == T - 1 and T > 1 and np.isfinite(q[[T - 2, T - 1]]).all():
            v[i] = circular_delta(q[-1], q[-2]) / (t[-1] - t[-2])
    return v


def temporal_prior_residuals(q, timestamps, sigma, kind="revolute"):
    """NumPy twin of ``torch_lsq._Problem.prior_rows`` (same normalisation on irregular timestamps)."""
    q = np.asarray(q, float)
    ts = np.asarray(timestamps, float)
    d = np.diff(q)
    if kind == "revolute":
        d = wrap_pi(d)
    v = d / np.diff(ts)
    acc = np.diff(v) / ((ts[2:] - ts[:-2]) / 2)
    return acc / sigma


def max_step_violation(q, valid, kind="revolute"):
    """Largest |q[i+1] - q[i]| between consecutive valid samples (a continuous revolute lift has <= pi)."""
    q = np.asarray(q, float)
    i = np.flatnonzero(np.asarray(valid, bool) & np.isfinite(q))
    if len(i) < 2:
        return 0.0
    return float(np.max(np.abs(np.diff(q[i]))))


# --------------------------------------------------------------------------- provenance
def contract_sha256(root=None) -> str:
    """Hash of the algorithm version and every file that defines a revolute q(t) (cache key of q-dependent outputs)."""
    here = Path(root) if root is not None else Path(__file__).resolve().parent
    h = hashlib.sha256(ALGORITHM_VERSION.encode())
    for name in CONTRACT_FILES:
        p = here / name
        h.update(name.encode())
        h.update(p.read_bytes() if p.is_file() else b"<missing>")
    return h.hexdigest()


def contract() -> dict:
    return dict(schema="forceartgs.revolute_branch_contract/1", algorithm=ALGORITHM_VERSION,
                sha256=contract_sha256(), files=list(CONTRACT_FILES), defaults=dict(DEFAULTS))
