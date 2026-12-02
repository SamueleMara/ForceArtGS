"""Independent, physically grounded checks for the REVOLUTE and the PRISMATIC candidate (unified joint decision spec,
FORCEARTGS_CODEX_UNIFIED_PHYSICAL_JOINT_DECISION sections 3-6).

Every check is evaluated for BOTH candidates on the same evidence record and returns PASS / FAIL / ABSTAIN (force:
SUPPORTS / OPPOSES / NONDISCRIMINATIVE / UNAVAILABLE). A FAIL is *hard* (``hard_contradictions``) only when an
independent physical measurement resolves it; otherwise it is a weak contradiction. ``ABSTAIN`` counts as neither.

Inputs are classification evidence only: camera RGB-D tracks (base-relative when the base is nudged), the existing
fitted R/P candidates, observed static/moving interface geometry, recorded TCP positions on documented STICKING contact
segments, and the measured 3-component force direction. No torque, wrench moment, dynamics, inertia, damping,
friction, PINN, PhysX / SAPIEN or rendering score is read here.

Camera balance (section 4): each camera is ONE vote. Rotation and translation are voted independently against the
camera's OWN static-patch null; the track count is only a reliability gate, never extra votes. A camera with no stable
rotation axis can still confirm a translation.

Rigid-motion closure (FORCEARTGS_CODEX_RIGID_MOTION_CLOSURE_P0, supersedes the remote-hinge ratio and the camera
override of a failed hinge): a camera votes ROTATING only when its rotation beats its own null, its axis is stable AND
that rotation, inserted about the frozen hinge line, reproduces the measured 3D travel of the same tracks
(``kinematic_closure``). A rotation beyond the null that fails closure is INCONSISTENT_ROTATION: never an R vote, and
it is discounted everywhere (it cannot make a slide "rotate" either).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

DEFAULTS = dict(
    min_camera_moving_tracks=20,        # a camera votes only with >= this many moving-support tracks ...
    min_camera_intervals=3,             # ... and >= this many valid rigid intervals (reliability gate, not weight)
    max_camera_axis_disagreement_deg=25.0,
    max_camera_translation_disagreement_deg=30.0,
    prismatic_margin=3.0,               # a hinge is excluded when it needs > margin x max(upper bound, null) rotation
    max_axis_disagreement_deg=15.0,
    max_support_noise_ratio=2.0,
    interface_min_cameras=2,
    contact_k_sigma=3.0,
    contact_min_points=4,
    min_moving_tracks=20,
)
CHECKS = ("camera_motion", "rigid_kinematics", "kinematic_closure", "assembly_geometry", "contact_material_path",
          "heldout_rgbd")
PASS, FAIL, ABSTAIN = "PASS", "FAIL", "ABSTAIN"
KINDS = ("revolute", "prismatic")
SELECTOR_FILES = ("physical_selection.py", "selection_admissibility.py", "kinematic_closure.py",
                  "force_guided_selection.py", "motion_field.py",
                  "rotation_observability.py", "assembly_geometry.py", "contact_modes.py", "distinguishability.py",
                  "support_consistency.py", "selection_v2.py", "wrench_physics.py", "force_convention.py",
                  "integration_contract.py", "offline_reselect.py",
                  # the revolute q(t) contract (angle_branch): the v2 refit and every q-derived evidence depend on it
                  "angle_branch.py", "geometry_fit.py", "torch_lsq.py", "candidates.py", "frozen_joint_extension.py",
                  "tcp_contact.py")


CALLER_FILES = ("pipelines/joint_aware_reconstruction.py",)      # the live controller that consumes B3 (repo-relative)


def selector_code_sha256(root=None) -> str:
    """Hash of every source file the joint decision depends on (cache key: an edit invalidates cached decisions):
    the selector package files plus the live caller and the authority hand-off."""
    h = hashlib.sha256()
    here = Path(root) if root is not None else Path(__file__).resolve().parent
    for name in SELECTOR_FILES:
        p = here / name
        h.update(name.encode())
        h.update(p.read_bytes() if p.is_file() else b"<missing>")
    repo = Path(__file__).resolve().parents[2]
    for name in CALLER_FILES:
        p = repo / name
        h.update(name.encode())
        h.update(p.read_bytes() if p.is_file() else b"<missing>")
    return h.hexdigest()


def _f(x, nd=3):
    try:
        return f"{float(x):.{nd}g}"
    except (TypeError, ValueError):
        return str(x)


def _jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def _ang(a, b, signed=False):
    if a is None or b is None:
        return None
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return None
    c = float(a @ b) / (na * nb)
    return float(np.degrees(np.arccos(np.clip(c if signed else abs(c), -1.0, 1.0))))


# ============================================================================================ time alignment (6)
@dataclasses.dataclass
class JointSelectionTimeAlignment:
    """One row per model frame. Every per-frame array handed to a selector check must match ``T`` exactly: nothing
    is broadcast, interpolated or re-indexed silently."""
    rgbd_frame_index: np.ndarray
    source_frame_index: np.ndarray
    timestamp_s: np.ndarray
    arrays: dict = dataclasses.field(default_factory=dict)

    @property
    def T(self):
        return len(self.timestamp_s)

    def validate(self):
        T = self.T
        for name, a in (("rgbd_frame_index", self.rgbd_frame_index), ("source_frame_index", self.source_frame_index)):
            if len(a) != T:
                raise ValueError(f"time alignment: {name} has {len(a)} rows, timestamps {T}")
        if T and not np.all(np.isfinite(self.timestamp_s)):
            raise ValueError("time alignment: non-finite timestamps")
        if T > 1 and not (np.all(np.diff(self.source_frame_index) > 0) and np.all(np.diff(self.timestamp_s) >= 0)):
            raise ValueError("time alignment: source frame indices / timestamps are not increasing")
        for name, a in self.arrays.items():
            if a is None:
                continue
            if len(a) != T:
                raise ValueError(f"time alignment: {name} has {len(a)} rows for {T} model frames (no broadcasting, "
                                 "no re-indexing)")
        return self


def check_alignment(frame_map, **arrays) -> JointSelectionTimeAlignment:
    return JointSelectionTimeAlignment(np.asarray(frame_map.rgbd_frame_index), np.asarray(frame_map.source_frame_index),
                                       np.asarray(frame_map.timestamp_s, float), arrays).validate()


# ============================================================================================ camera motion (4)
def base_frame_table(tab, obs, static_core, base_report):
    """A copy of ``tab`` with X expressed in the base frame when the base nudge was compensated in the support
    (support_consistency base_compensation applied); otherwise ``tab`` itself."""
    if not (base_report or {}).get("applied"):
        return tab, dict(frame="WORLD", reason=(base_report or {}).get("reason", "base compensation not applied"))
    from .support_consistency import estimate_base_motion
    bm = estimate_base_motion(obs, np.asarray(static_core, bool))
    if bm.get("status") != "OK":
        return tab, dict(frame="WORLD", reason=f"base motion re-estimate {bm.get('status')}")
    import copy
    t2 = copy.copy(tab)
    X = tab.X.copy()
    R, p = np.asarray(bm["R"]), np.asarray(bm["p"])
    for t in range(X.shape[0]):
        ok = np.isfinite(X[t]).all(1)
        X[t, ok] = (X[t, ok] - p[t]) @ R[t]
    t2.X = X
    return t2, dict(frame="BASE", excursion_m=bm.get("excursion_m"), n_base_tracks=bm.get("n_base_tracks"))


def camera_motion_evidence(tab, support, boundaries, noise, calibs, *, seed=0, null_patches=40, min_sigma=3.0,
                           implied_min_rotation_deg=None, p_axis=None, cfg=None, log=None, closure=None) -> dict:
    """Per-camera finite rigid motion of the moving support (one camera at a time), each against its OWN static-patch
    rotation / translation null; then camera votes, consensus and leave-one-camera-out consensus."""
    from .motion_field import chained_intervals, estimate_shared_angular_axis, rotation_vs_translation_evidence
    from .rotation_observability import calibrate_rotation_null
    c = dict(DEFAULTS, **(cfg or {}))
    obs = tab.obs
    M_all = np.asarray(support["M_proposal"], bool)
    S_all = np.asarray(support["S_core"], bool)
    per = {}
    for ci, cid in enumerate(obs.camera_ids):
        cam = np.asarray(obs.track_camera) == ci
        M, S = M_all & cam, S_all & cam
        row = dict(camera=cid, n_moving_tracks=int(M.sum()), n_static_tracks=int(S.sum()))
        if M.sum() < 3:
            row.update(status="NO_MOVING_SUPPORT", n_valid_intervals=0)
            per[cid] = row
            continue
        ivs = chained_intervals(tab, M.astype(float), boundaries, noise, calibs, cameras=[cid], seed=seed)
        good = [iv for iv in ivs if iv.status == "OK"]
        sa = estimate_shared_angular_axis(ivs, min_sigma=min_sigma)
        null = calibrate_rotation_null(tab, S, ivs, axis=sa.get("axis"), n_patches=null_patches, seed=seed,
                                       calibs=calibs) if S.sum() >= 8 else dict(status="NO_NULL")
        rv = rotation_vs_translation_evidence(ivs, sa, null=null if null.get("status") == "OK" else None, min_blocks=3)
        disp = [np.asarray(iv.centroid_b) - np.asarray(iv.centroid_a) for iv in good if iv.centroid_a is not None]
        net = np.sum(disp, 0) if disp else None
        path = float(np.sum([np.linalg.norm(d) for d in disp])) if disp else None
        st_scale = [r.get("static_scale_mm") for r in null.get("per_interval", []) if r and r.get("status") == "OK"]
        mv_scale = [1000 * iv.diagnostics.get("robust_scale_m", np.nan) for iv in good]
        ratio = (float(np.nanmedian(mv_scale)) / max(float(np.nanmedian(st_scale)), 1e-6)
                 if st_scale and mv_scale else None)
        row.update(status="OK", n_intervals=len(ivs), n_valid_intervals=len(good),
                   inlier_fraction_median=float(np.nanmedian([iv.diagnostics.get("inlier_fraction", np.nan)
                                                              for iv in good])) if good else None,
                   moving_over_static_residual=ratio,
                   rotation=dict(detected=bool(rv.get("rotation_detected")), net_deg=rv.get("net_rotation_deg"),
                                 ci95_deg=rv.get("net_rotation_ci95_deg"),
                                 upper_bound_deg=rv.get("rotation_upper_bound_deg"),
                                 null_q95_deg=null.get("net_abs_rotation_q95_deg"),
                                 axis=sa.get("axis"), axis_identifiable=sa.get("axis_identifiable"),
                                 status=rv.get("status")),
                   translation=dict(net_m=None if net is None else net.tolist(),
                                    norm_m=None if net is None else float(np.linalg.norm(net)),
                                    null_q95_m=null.get("net_translation_q95_m"), path_length_m=path,
                                    straightness=None if not path else float(np.linalg.norm(net) / path),
                                    vs_prismatic_axis_deg=_ang(net, p_axis)),
                   null_status=null.get("status"))
        row["closure"] = _closure_summary((closure or {}).get("per_camera", {}).get(cid)) if closure else None
        per[cid] = row
        if log:
            log(f"[v2] camera {cid}: {row['n_moving_tracks']} moving tracks, rotation {row['rotation']['net_deg']} "
                f"deg (null {row['rotation']['null_q95_deg']}), translation {row['translation']['norm_m']} m "
                f"(null {row['translation']['null_q95_m']})")
    votes = {cid: camera_vote(r, implied_min_rotation_deg, c) for cid, r in per.items()}
    for cid in per:
        per[cid]["vote"] = votes[cid]
    cons = camera_consensus(votes, c)
    loo = {cid: camera_consensus({k: v for k, v in votes.items() if k != cid}, c) for cid in votes} \
        if len(votes) > 1 else {}
    kc = None if closure is None else dict(candidates=closure.get("candidates"),
                                           pooled=_closure_summary(closure.get("pooled")),
                                           time_alignment=closure.get("time_alignment"), intervals=closure.get("intervals"))
    return _jsonable(dict(schema="forceartgs.per_camera_motion/v2", per_camera=per, votes=votes, consensus=cons,
                          kinematic_closure=kc,
                          leave_one_camera_out={k: dict(rotation=v["rotation"], translation=v["translation"])
                                                for k, v in loo.items()},
                          implied_min_rotation_deg=implied_min_rotation_deg, config=c,
                          rule="one vote per camera; rotation and translation voted independently against the camera's "
                               "own static-patch null; a rotation vote also needs a stable axis and rigid-motion closure "
                               "about the frozen hinge; track count is a reliability gate only"))


def _closure_summary(pc):
    if not pc:
        return None
    return {k: v for k, v in pc.items() if k not in ("skipped_intervals",)}


def camera_vote(row: dict, implied_min_rotation_deg=None, cfg=None) -> dict:
    """ROTATING / NOT_ROTATING / ABSTAIN and TRANSLATING / NO_TRANSLATION / ABSTAIN for one camera."""
    c = dict(DEFAULTS, **(cfg or {}))
    rel_reason = None
    if row.get("status") != "OK":
        rel_reason = row.get("status", "no evidence")
    elif row.get("n_moving_tracks", 0) < c["min_camera_moving_tracks"]:
        rel_reason = f"{row['n_moving_tracks']} moving tracks < {c['min_camera_moving_tracks']}"
    elif row.get("n_valid_intervals", 0) < c["min_camera_intervals"]:
        rel_reason = f"{row['n_valid_intervals']} valid intervals < {c['min_camera_intervals']}"
    if rel_reason:
        return dict(reliable=False, reason=rel_reason, rotation="ABSTAIN", translation="ABSTAIN", axis=None,
                    translation_vec=None)
    rot, tr = row.get("rotation") or {}, row.get("translation") or {}
    ub, nq = rot.get("upper_bound_deg"), rot.get("null_q95_deg")
    cl = row.get("closure") or {}
    cr = cl.get("camera_rotation") or {}
    netc = None
    if cl:
        from .kinematic_closure import net_rotation_closure
        netc = net_rotation_closure(rot, tr, cl.get("fitted_hinge_radial_distance_median_m"))
        if netc["verdict"] == FAIL and cr.get("verdict") != FAIL:
            cr = dict(verdict=FAIL, reason="clip level: " + netc["reason"],
                      inconsistent_share=cr.get("inconsistent_share"), max_rho=cr.get("max_rho"))
    crf = cl.get("refit_supported") or {}
    closure_note = None
    if nq is None:
        r_vote, r_why = "ABSTAIN", "no own no-rotation null"
    elif rot.get("detected"):
        base = (f"{_f(rot.get('net_deg'))} deg (CI {np.round(rot.get('ci95_deg') or [], 1).tolist()}) beyond own null "
                f"{_f(nq)} deg")
        if not cl:
            r_vote, r_why = "ABSTAIN", base + ", but no rigid-motion closure evidence (an angle beyond the null alone "\
                                              "never confirms a hinge)"
        elif cr.get("verdict") == "FAIL" and crf.get("verdict") != "PASS":
            r_vote, r_why = "INCONSISTENT_ROTATION", (base + "; CAMERA_ROTATION_KINEMATICALLY_INCONSISTENT about the "
                                                      f"fitted hinge: {cr.get('reason')}")
        elif not rot.get("axis_identifiable"):
            r_vote, r_why = "ABSTAIN", base + ", but its axis is not stable across intervals"
        elif cr.get("verdict") == "PASS":
            r_vote, r_why = "ROTATING", base + f"; closes the measured travel about the fitted hinge ({cr.get('reason')})"
        elif cr.get("verdict") == "FAIL" and crf.get("verdict") == "PASS":
            r_vote, r_why = "ROTATING", (base + "; inconsistent with the FITTED hinge, but its held-out blocks reject a "
                                         "slide and close about the restricted refit hinge on the observed interface "
                                         f"({crf.get('reason')})")
            closure_note = "REFIT_HINGE"
        else:
            r_vote, r_why = "ABSTAIN", base + f"; closure unresolved ({cr.get('reason')})"
    elif implied_min_rotation_deg is not None and ub is not None and \
            implied_min_rotation_deg > c["prismatic_margin"] * max(ub, nq):
        r_vote, r_why = "NOT_ROTATING", (f"own upper bound {_f(ub)} / null {_f(nq)} deg far below the "
                                         f"{_f(implied_min_rotation_deg)} deg any hinge on the interface needs")
    else:
        r_vote, r_why = "ABSTAIN", (f"no rotation beyond own null {_f(nq)} deg, but too little power to exclude a "
                                    f"hinge (needs {implied_min_rotation_deg} deg, upper bound {ub})")
    tn, tq = tr.get("norm_m"), tr.get("null_q95_m")
    if tn is None or tq is None:
        t_vote, t_why = "ABSTAIN", "no own translation null"
    elif tn > tq:
        t_vote, t_why = "TRANSLATING", f"{_f(tn)} m > own null q95 {_f(tq)} m"
    else:
        t_vote, t_why = "NO_TRANSLATION", f"{_f(tn)} m <= own null q95 {_f(tq)} m"
    return dict(reliable=True, rotation=r_vote, rotation_reason=r_why, translation=t_vote, translation_reason=t_why,
                axis=rot.get("axis") if r_vote == "ROTATING" else None, translation_vec=tr.get("net_m"),
                rotation_measured=dict(net_deg=rot.get("net_deg"), ci95_deg=rot.get("ci95_deg"), null_q95_deg=nq,
                                       axis_identifiable=rot.get("axis_identifiable")),
                closure=dict(camera_rotation=cr.get("verdict"), inconsistent_share=cr.get("inconsistent_share"),
                             max_rho=cr.get("max_rho"), refit=crf.get("verdict"), note=closure_note,
                             net=netc) if cl else None)


def camera_consensus(votes: dict, cfg=None) -> dict:
    c = dict(DEFAULTS, **(cfg or {}))
    rel = {k: v for k, v in votes.items() if v.get("reliable")}
    rot = [k for k, v in rel.items() if v["rotation"] == "ROTATING"]
    no_rot = [k for k, v in rel.items() if v["rotation"] == "NOT_ROTATING"]
    inc = [k for k, v in rel.items() if v["rotation"] == "INCONSISTENT_ROTATION"]
    axes = [np.asarray(rel[k]["axis"], float) for k in rot if rel[k].get("axis") is not None]
    pair = [_ang(a, b) for i, a in enumerate(axes) for b in axes[i + 1:]]
    axes_agree = all(p is not None and p <= c["max_camera_axis_disagreement_deg"] for p in pair)
    if not rel:
        r = "NO_RELIABLE_CAMERA"
    elif len(rot) > len(no_rot) and 2 * len(rot) <= len(rel):
        # rotating cameras outnumber the deniers but are not a majority of the reliable cameras (the others lack the
        # power to see it): no cross-camera agreement -> neither confirmed nor denied
        r = "MINORITY_ROTATION"
    elif len(rot) > len(no_rot):
        r = "ROTATION" if axes_agree else "AXIS_DISAGREEMENT"
    elif not rot and not no_rot:
        r = "INCONSISTENT_ROTATION" if inc else "NO_CAMERA_POWER"
    else:
        r = "NO_ROTATION"
    trans = [k for k, v in rel.items() if v["translation"] == "TRANSLATING"]
    no_trans = [k for k, v in rel.items() if v["translation"] == "NO_TRANSLATION"]
    vecs = [np.asarray(rel[k]["translation_vec"], float) for k in trans if rel[k].get("translation_vec") is not None]
    tpair = [_ang(a, b, signed=True) for i, a in enumerate(vecs) for b in vecs[i + 1:]]
    t_agree = all(p is not None and p <= c["max_camera_translation_disagreement_deg"] for p in tpair)
    if not rel:
        t = "NO_RELIABLE_CAMERA"
    elif len(trans) > len(no_trans):
        t = "TRANSLATION" if t_agree else "DIRECTION_DISAGREEMENT"
    elif not trans and not no_trans:
        t = "NO_CAMERA_POWER"
    else:
        t = "NO_TRANSLATION"
    return dict(rotation=r, translation=t, n_cameras=len(votes), n_reliable=len(rel), rotating=rot, not_rotating=no_rot,
                inconsistent_rotation=inc,
                translating=trans, not_translating=no_trans, rotating_axes_pairwise_deg=pair,
                translation_pairwise_deg=tpair)


def rotation_status(rot: dict, shared_axis: dict, camera: dict | None, hinge_contradicted: bool = False) -> dict:
    """Combine the pooled hinge-free rotation with the camera-balanced votes.

    CONFIRMED            a strict MAJORITY of the reliable cameras each rotate beyond their own null about one stable
                         axis AND close the measured travel about the hinge (one vote each)
    CONFIRMED_BY_CAMERAS same; the pooled field did not clear its null
    KINEMATICALLY_INCONSISTENT  cameras / the pooled field report a rotation beyond the null that does NOT close the
                         measured 3D travel about the hinge: discounted (neither R support nor a rotating slide)
    POOLED_ONLY          pooled rotation beyond the null that also closes about the hinge; no reliable camera has the
                         power to confirm or deny it
    POOLED_UNVERIFIED    pooled rotation beyond the null whose closure is unresolved / unavailable (not measured)
    DISPUTED             pooled rotation, but reliable cameras with power see none / disagree on the axis
    EXCLUDED_BY_CAMERAS  no pooled rotation and reliable cameras with power exclude any hinge on the interface
    NOT_DETECTED         nothing beyond the null
    ``measured`` = CONFIRMED / CONFIRMED_BY_CAMERAS / POOLED_ONLY: a rotation beyond the calibrated null that is also
    kinematically consistent with a fixed hinge line."""
    pooled = bool(rot.get("rotation_detected"))
    axis_ok = bool(shared_axis.get("axis_identifiable"))
    cc = (camera or {}).get("consensus")
    pcl = (((camera or {}).get("kinematic_closure") or {}).get("pooled") or {}).get("camera_rotation") or {}
    pooled_closes = pcl.get("verdict") == "PASS"
    pooled_inconsistent = pcl.get("verdict") == "FAIL"

    def pooled_only(why0):
        if not pooled:
            return "NOT_DETECTED", why0
        if pooled_closes:
            return "POOLED_ONLY", why0 + "; the pooled rotation closes about the hinge"
        if pooled_inconsistent:
            return "KINEMATICALLY_INCONSISTENT", why0 + f"; pooled rotation does not close: {pcl.get('reason')}"
        return "POOLED_UNVERIFIED", why0 + f"; pooled rotation closure {pcl.get('verdict', 'unavailable')}"
    if cc is None:
        s, why = pooled_only("no per-camera evidence")
    elif cc["rotation"] == "INCONSISTENT_ROTATION":
        s, why = "KINEMATICALLY_INCONSISTENT", (f"cameras {cc.get('inconsistent_rotation')} report rotations beyond "
                                                "their nulls that do not close the measured travel about the hinge")
    elif cc["rotation"] == "ROTATION":
        s, why = ("CONFIRMED" if pooled else "CONFIRMED_BY_CAMERAS"), f"rotating cameras {cc['rotating']}"
    elif cc["rotation"] in ("NO_CAMERA_POWER", "NO_RELIABLE_CAMERA", "MINORITY_ROTATION"):
        s, why = pooled_only(cc["rotation"])
    elif cc["rotation"] == "AXIS_DISAGREEMENT":
        s, why = ("DISPUTED" if pooled else "NOT_DETECTED"), f"rotating cameras disagree on the axis {cc['rotating_axes_pairwise_deg']}"
    else:
        s = "DISPUTED" if pooled else ("EXCLUDED_BY_CAMERAS" if cc["not_rotating"] else "NOT_DETECTED")
        why = f"not rotating (with power): {cc['not_rotating']}; rotating: {cc['rotating']}"
    via_refit = bool(cc and any(((v.get("closure") or {}).get("note") == "REFIT_HINGE")
                                for k, v in ((camera or {}).get("votes") or {}).items()
                                if k in (cc.get("rotating") or [])))
    if hinge_contradicted and s in ("CONFIRMED", "CONFIRMED_BY_CAMERAS", "POOLED_ONLY") and not via_refit:
        # the rotation closes about a hinge the observed assembly contradicts: material only if a pure translation
        # FAILS to close the same displacements; otherwise it is the remote-hinge tiny-angle form of a translation
        kc = (camera or {}).get("kinematic_closure") or {}
        tv = [((kc.get("pooled") or {}).get("translation") or {}).get("verdict")]
        tv += [(((r.get("closure") or {}).get("translation")) or {}).get("verdict")
               for k, r in ((camera or {}).get("per_camera") or {}).items() if k in ((cc or {}).get("rotating") or [])]
        if FAIL not in tv:
            s, why = "TRANSLATION_LIKE", (why + "; it closes only about an assembly-contradicted hinge and a pure "
                                          "translation closes the same displacements: translation-like, not material")
    measured = s in ("CONFIRMED", "CONFIRMED_BY_CAMERAS", "POOLED_ONLY")
    return dict(status=s, measured=bool(measured), pooled_detected=pooled, pooled_axis_identifiable=axis_ok,
                camera_confirmed=s in ("CONFIRMED", "CONFIRMED_BY_CAMERAS"), reason=why,
                discounted=s in ("KINEMATICALLY_INCONSISTENT", "POOLED_UNVERIFIED", "TRANSLATION_LIKE"),
                via_refit_hinge=via_refit)


# ============================================================================================ contact path (5)
def contact_path_evidence(segments, p_tcp, cands, *, cfg=None, base_T=None) -> dict:
    """Recorded TCP positions on each documented STICKING segment, compared independently per segment with the
    candidate-predicted material-point path: P predicts a straight segment, R an arc of sagitta L^2 / (8 r) at the
    TCP's distance r from the hinge. Only a resolved difference (k sigma of the measured sagitta) is a FAIL; a sliding /
    unknown-slip segment ABSTAINs (the TCP is not a material point); a tiny predicted sagitta ABSTAINs."""
    c = dict(DEFAULTS, **(cfg or {}))
    k = c["contact_k_sigma"]
    p_tcp = None if p_tcp is None else np.asarray(p_tcp, float)
    rows = []
    for s in segments or []:
        sid, mode = s.get("segment_id"), s.get("slip_mode")
        t = np.asarray(s.get("model_time_indices") or [], int)
        r = dict(segment_id=sid, mode=mode, n_points=int(len(t)))
        if not (s.get("confirmed") or s.get("state") == "contact_confirmed"):
            r.update(status=ABSTAIN, reason="contact not independently confirmed")
        elif mode not in ("stick_hard", "stick_soft"):
            r.update(status=ABSTAIN, reason=f"{mode} contact: the TCP is not a fixed material point (no curvature "
                                            "test; existing sliding/normal constraints only)")
        elif p_tcp is None:
            r.update(status=ABSTAIN, reason="no recorded TCP positions")
        elif len(t) < c["contact_min_points"] or t.max() >= len(p_tcp):
            r.update(status=ABSTAIN, reason=f"{len(t)} sticking rows (< {c['contact_min_points']}) or out of range")
        else:
            W = p_tcp[t]
            if base_T is not None:
                Tb = np.asarray(base_T, float)[t]
                W = np.einsum("nji,nj->ni", Tb[:, :3, :3], W - Tb[:, :3, 3])
            sig = float(s.get("sigma_tcp_position_m") or 0.015)
            r.update(_segment_geometry(W, sig, cands, k), status="SCORED", sigma_tcp_position_m=sig,
                     sigma_provenance=s.get("sigma_provenance"))
        rows.append(r)
    out = {}
    for kind in KINDS:
        sc = [r for r in rows if r.get("status") == "SCORED"]
        res = [r["verdict"][kind] for r in sc if kind in r.get("verdict", {})]
        fails = [r["segment_id"] for r in sc if r.get("verdict", {}).get(kind) == FAIL]
        passes = [r["segment_id"] for r in sc if r.get("verdict", {}).get(kind) == PASS]
        if fails and not passes:
            v = FAIL
        elif passes and not fails:
            v = PASS
        else:
            v = ABSTAIN
        out[kind] = dict(status=v, failing_segments=fails, passing_segments=passes, n_scored_segments=len(res),
                         rule="each sticking segment scored on its own anchor; FAIL only if resolved and not "
                              "contradicted by another segment")
    return _jsonable(dict(schema="forceartgs.contact_path_evidence/v1", segments=rows, per_candidate=out,
                          frame="BASE" if base_T is not None else "WORLD (base_link)"))


def _segment_geometry(W, sig, cands, k):
    m = W.mean(0)
    _, sv, Vt = np.linalg.svd(W - m)
    d1, d2 = Vt[0], Vt[1]
    x, y = (W - m) @ d1, (W - m) @ d2
    L = float(x.max() - x.min())
    A = np.c_[x ** 2, x, np.ones_like(x)]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    cov = sig ** 2 * np.linalg.pinv(A.T @ A)
    sag = float(abs(coef[0]) * (L / 2) ** 2)
    sag_sd = float(np.sqrt(max(cov[0, 0], 0.0)) * (L / 2) ** 2)
    perp = np.linalg.norm((W - m) - np.outer((W - m) @ d1, d1), axis=1)
    out = dict(chord_length_m=L, measured_sagitta_m=sag, measured_sagitta_sd_m=sag_sd,
               line_rms_m=float(np.sqrt(np.mean(perp ** 2))), line_rms_over_sigma=float(np.sqrt(np.mean(perp ** 2)) / sig))
    resolved_curve = sag > k * sag_sd and sag > k * sig / np.sqrt(len(W))
    verdict, pred = {}, {}
    rc = cands.get("revolute") or {}
    if rc.get("axis") is not None and rc.get("origin") is not None:
        u = np.asarray(rc["axis"], float)
        u = u / np.linalg.norm(u)
        rr = m - np.asarray(rc["origin"], float)
        radius = float(np.linalg.norm(rr - (rr @ u) * u))
        sp = L ** 2 / (8 * max(radius, 1e-9))
        pred["revolute"] = dict(radius_m=radius, predicted_sagitta_m=sp)
        if sp <= k * sag_sd:
            verdict["revolute"] = ABSTAIN                  # huge radius: an arc this flat is not resolvable (D11)
        elif abs(sag - sp) > k * max(sag_sd, 1e-12):
            verdict["revolute"] = FAIL
        else:
            verdict["revolute"] = PASS
    else:
        verdict["revolute"] = ABSTAIN
    sp_r = (pred.get("revolute") or {}).get("predicted_sagitta_m")
    if resolved_curve:
        verdict["prismatic"] = FAIL
    elif sp_r is not None and sp_r > k * sag_sd:
        verdict["prismatic"] = PASS                        # straight within a resolution that would show the R arc
    else:
        verdict["prismatic"] = ABSTAIN                     # straight, but not resolved against the alternative (D12)
    out.update(predicted=pred, verdict=verdict, resolved_curvature=bool(resolved_curve))
    return out


# ============================================================================================ force (6)
def force_support(force_guided: dict | None) -> dict:
    """3D force direction as SUPPORTING evidence only (never a hard FAIL, never a torque / power veto)."""
    fg = force_guided or {}
    st = fg.get("status")
    if st == "FAVOURS_PRISMATIC":
        m = dict(prismatic="SUPPORTS", revolute="OPPOSES")
    elif st == "FAVOURS_REVOLUTE":
        m = dict(prismatic="OPPOSES", revolute="SUPPORTS")
    elif st in (None, "FORCE_UNAVAILABLE", "DIAGNOSTIC_ONLY"):
        m = dict(prismatic="UNAVAILABLE", revolute="UNAVAILABLE")
    else:
        m = dict(prismatic="NONDISCRIMINATIVE", revolute="NONDISCRIMINATIVE")
    return dict(per_candidate=m, status=st or "FORCE_UNAVAILABLE", reason=fg.get("reason"),
                semantics="SUPPORTS / OPPOSES = held-out 3D force direction aligns better / worse with the candidate's "
                          "predicted material velocity beyond bootstrap CI and time-shift null; a braking / opposing "
                          "force (negative F.v) is never a FAIL")


# ============================================================================================ candidate assessment
def assess_candidates(ev: dict, cfg=None) -> dict:
    """Both candidates on the same evidence record. Returns {kind: assessment} with checks, hard / weak
    contradictions and the measurements they rest on; plus 'shared' derived quantities."""
    c = dict(DEFAULTS, **(cfg or {}))
    mo = ev["motion"]
    rot, sa, hinge = mo.get("rotation", {}) or {}, mo.get("shared_axis", {}) or {}, mo.get("hinge", {}) or {}
    null, quality = mo.get("null", {}) or {}, mo.get("support_quality", {}) or {}
    asm = ev.get("assembly", {}) or {}
    pred = ev.get("predictive", {}) or {}
    sep, ho = pred.get("separation", {}) or {}, pred.get("heldout", {}) or {}
    rob = ev.get("robot", {}) or {}
    fits = ev.get("fits", {}) or {}
    cam = ev.get("camera")
    cp = ev.get("contact_path")
    rs = rotation_status(rot, sa, cam, hinge_contradicted=((ev.get("assembly") or {}).get("hinge_fit") or {}).get(
        "verdict") == "CONTRADICTED")
    cc = (cam or {}).get("consensus") or {}
    A = {k: dict(candidate=k, checks={}, hard_contradictions=[], weak_evidence=[], positive_evidence=[],
                 measurements={}) for k in KINDS}

    def put(kind, check, verdict, why, hard=False, code=None):
        A[kind]["checks"][check] = dict(verdict=verdict, reason=why)
        if verdict == FAIL:
            (A[kind]["hard_contradictions"] if hard else A[kind]["weak_evidence"]).append(
                dict(check=check, code=code or check.upper(), reason=why))
        elif verdict == PASS:
            A[kind]["positive_evidence"].append(dict(check=check, reason=why))

    # -------------------------------------------------- motion significance (shared)
    trans = rot.get("net_centroid_translation_norm_m")
    tnull = null.get("net_translation_q95_m")
    n_mov = (ev.get("support", {}).get("counts") or {}).get("M_proposal", 0)
    cam_trans = cc.get("translation") == "TRANSLATION"
    moving = n_mov >= c["min_moving_tracks"] and (rs["measured"] or cam_trans or
                                                   (trans is not None and tnull is not None and trans > tnull))
    noise_ratio = quality.get("moving_over_static_residual")
    reliable = noise_ratio is not None and noise_ratio <= c["max_support_noise_ratio"]
    imp = (asm.get("implied") or {}).get("implied_min_rotation_deg")
    ub, mdr = rot.get("rotation_upper_bound_deg"), null.get("net_abs_rotation_q95_deg")
    hinges_excluded = (imp is not None and ub is not None and mdr is not None and
                       imp > c["prismatic_margin"] * max(ub, mdr))
    # -------------------------------------------------- camera_motion (camera-balanced votes)
    if cam is None or not cc:
        for k in KINDS:
            put(k, "camera_motion", ABSTAIN, "no per-camera evidence")
    else:
        if cc["rotation"] == "ROTATION" and rs["status"] == "TRANSLATION_LIKE":
            put("revolute", "camera_motion", ABSTAIN, f"cameras {cc['rotating']} rotate about the fitted hinge only in its "
                                                      "translation-like limit (assembly-contradicted hinge, a pure "
                                                      "translation closes the same displacements)")
            put("prismatic", "camera_motion", PASS if cam_trans else ABSTAIN,
                f"cameras {cc['translating']} translate; the rotation is translation-like, not material")
        elif cc["rotation"] == "ROTATION":
            put("revolute", "camera_motion", PASS, f"reliable cameras {cc['rotating']} each rotate beyond their own "
                                                   f"null about one axis (not rotating: {cc['not_rotating']})")
            put("prismatic", "camera_motion", FAIL, "a slide cannot rotate: reliable cameras confirm a rotation "
                                                    f"({cc['rotating']}, one vote each)", hard=True,
                code="CAMERA_CONFIRMED_ROTATION")
        elif cc["rotation"] == "INCONSISTENT_ROTATION":
            put("revolute", "camera_motion", FAIL, f"cameras {cc['inconsistent_rotation']} report rotations beyond their "
                                                   "own nulls that do NOT close the measured 3D travel about the fitted "
                                                   "hinge: no camera supports this hinge", hard=False,
                code="CAMERA_ROTATION_KINEMATICALLY_INCONSISTENT")
            if cam_trans:
                put("prismatic", "camera_motion", PASS, f"cameras {cc['translating']} translate beyond their own null; "
                                                        "their claimed rotations are kinematically inconsistent and "
                                                        "discounted")
            else:
                put("prismatic", "camera_motion", ABSTAIN, f"camera translation consensus {cc['translation']}")
        elif cc["rotation"] == "NO_ROTATION" and cc["not_rotating"]:
            put("revolute", "camera_motion", FAIL, f"reliable cameras {cc['not_rotating']} have the power to see any "
                                                   "hinge on the interface and see no rotation", hard=not rs["pooled_detected"],
                code="ROTATION_EXCLUDED_BY_CAMERAS")
            if cam_trans:
                put("prismatic", "camera_motion", PASS, f"cameras {cc['translating']} translate beyond their own null, "
                                                        f"without measurable rotation ({cc['not_rotating']})")
            else:
                put("prismatic", "camera_motion", ABSTAIN, f"camera translation consensus {cc['translation']}")
        else:
            put("revolute", "camera_motion", ABSTAIN, f"camera rotation consensus {cc['rotation']}")
            if cam_trans and not rs["measured"]:
                put("prismatic", "camera_motion", PASS, f"cameras {cc['translating']} translate beyond their own null; "
                                                        "no camera measures a rotation")
            else:
                put("prismatic", "camera_motion", ABSTAIN, f"camera translation {cc['translation']}, rotation "
                                                           f"{cc['rotation']}")
    # -------------------------------------------------- rigid kinematics (pooled field vs fitted candidates)
    fitR, fitP = fits.get("revolute") or {}, fits.get("prismatic") or {}
    d_axis = _ang(sa.get("axis"), fitR.get("axis"))
    if rs["measured"]:
        if not sa.get("axis_identifiable"):
            put("revolute", "rigid_kinematics", ABSTAIN, f"rotation measured ({rs['status']}) but its axis is not "
                                                         "stable across intervals")
        elif d_axis is not None and d_axis > c["max_axis_disagreement_deg"]:
            put("revolute", "rigid_kinematics", FAIL, f"fitted revolute axis {_f(d_axis)} deg from the hinge-free "
                                                      "rotation axis", code="FIT_FIELD_AXIS_DISAGREE")
        elif hinge.get("status") == "OK":
            put("revolute", "rigid_kinematics", PASS, f"rotation {_f(rot.get('net_rotation_deg'))} deg (CI "
                                                      f"{np.round(rot.get('net_rotation_ci95_deg') or [], 1).tolist()}) "
                                                      f"about a stable axis, hinge line sd {_f(hinge.get('line_sd_m'))} m")
        else:
            put("revolute", "rigid_kinematics", ABSTAIN, f"rotation measured but hinge line {hinge.get('status')}")
        put("prismatic", "rigid_kinematics", FAIL, f"a slide has zero rotation; measured {rot.get('net_rotation_deg')} "
                                                   f"deg ({rs['status']})", hard=True, code="SLIDE_CANNOT_ROTATE")
    else:
        if hinges_excluded and not rs["pooled_detected"]:
            put("revolute", "rigid_kinematics", FAIL, f"any hinge on the observed interface needs >= {_f(imp)} deg; "
                                                      f"upper bound {_f(ub)} / detectability {_f(mdr)} deg",
                hard=True, code="ROTATION_EXCLUDED")
        else:
            put("revolute", "rigid_kinematics", ABSTAIN, f"no measured rotation ({rs['status']}); a hinge needing "
                                                         f"{imp} deg is not excluded (upper bound {ub}, null {mdr})")
        p_dir = _ang(rot.get("net_centroid_translation_m"), fitP.get("axis"))
        if not (trans is not None and tnull is not None and trans > tnull):
            put("prismatic", "rigid_kinematics", ABSTAIN, f"net translation {trans} m not beyond null {tnull} m")
        elif not reliable:
            put("prismatic", "rigid_kinematics", ABSTAIN, f"moving support noise {noise_ratio} x static (> "
                                                          f"{c['max_support_noise_ratio']}): a small rotation may hide")
        elif p_dir is not None and p_dir > c["max_axis_disagreement_deg"]:
            put("prismatic", "rigid_kinematics", FAIL, f"net support translation {_f(p_dir)} deg from the fitted slide "
                                                       "axis", code="SLIDE_AXIS_DISAGREE")
        else:
            put("prismatic", "rigid_kinematics", PASS, f"coherent translation {_f(trans)} m > null {_f(tnull)} m along "
                                                       f"the slide axis ({p_dir if p_dir is None else round(p_dir, 1)} "
                                                       "deg), no measured rotation")
    # -------------------------------------------------- rigid-motion closure of the frozen candidates (P0 closure spec)
    kc = (cam or {}).get("kinematic_closure") or {}
    kcand = kc.get("candidates") or {}
    rr = (kcand.get("revolute") or {}).get("restricted_refit") or {}
    refit_ok = (rr.get("supported") or {}).get("verdict") == PASS
    translation_like = None
    if not kcand:
        for k in KINDS:
            put(k, "kinematic_closure", ABSTAIN, "no rigid-motion closure evidence in the bundle")
    else:
        rc, pcl = kcand.get("revolute") or {}, kcand.get("prismatic") or {}
        hv = (rc.get("heldout") or {}).get("verdict", ABSTAIN)
        cams_txt = lambda d: f"failing {d.get('failing_cameras')}, closing {d.get('passing_cameras')}"  # noqa: E731
        if hv == FAIL and refit_ok:
            put("revolute", "kinematic_closure", ABSTAIN, "R_FIT_INVALID: the frozen fitted hinge does not close the "
                                                          f"held-out 3D travel ({cams_txt(rc['heldout'])}), but a "
                                                          "training-only restricted refit hinge through the observed "
                                                          "interface closes the held-out blocks AND the cameras' "
                                                          "rotations: revolute evidence kept, fitted geometry invalid")
            A["revolute"]["weak_evidence"].append(dict(check="kinematic_closure",
                                                       code="R_FIT_INVALID_RESTRICTED_REFIT_PLAUSIBLE",
                                                       reason="fitted hinge invalid; restricted refit plausible"))
        elif hv == FAIL:
            put("revolute", "kinematic_closure", FAIL, "the frozen revolute (hinge + fitted angle) does not close the "
                                                       f"measured held-out 3D travel ({cams_txt(rc['heldout'])})",
                hard=True, code="R_CLOSURE_FAILED")
        elif hv == PASS and rs["measured"]:
            put("revolute", "kinematic_closure", PASS, "the frozen hinge closes the held-out 3D travel "
                                                       f"({cams_txt(rc['heldout'])}) and the measured rotation is "
                                                       f"kinematically consistent with it ({rs['status']})")
        elif hv == PASS:
            translation_like = True
            put("revolute", "kinematic_closure", ABSTAIN, "the frozen hinge closes the held-out travel only as a "
                                                          "translation-like limit (tiny angle about the fitted line; "
                                                          f"no kinematically consistent rotation: {rs['status']}): "
                                                          "not evidence of a real hinge")
        else:
            put("revolute", "kinematic_closure", ABSTAIN, f"held-out closure unresolved ({cams_txt(rc.get('heldout') or {})})")
        pv = (pcl.get("heldout") or {}).get("verdict", ABSTAIN)
        if pv == FAIL:
            put("prismatic", "kinematic_closure", FAIL, "a common translation along the slide axis does not close the "
                                                        f"measured held-out 3D travel ({cams_txt(pcl['heldout'])})",
                hard=True, code="P_CLOSURE_FAILED")
        elif pv == PASS and not rs["measured"]:
            put("prismatic", "kinematic_closure", PASS, "a common translation along the slide axis closes the held-out "
                                                        f"3D travel ({cams_txt(pcl['heldout'])}); no kinematically "
                                                        f"consistent rotation ({rs['status']})")
        elif pv == PASS:
            put("prismatic", "kinematic_closure", ABSTAIN, "translation closes the held-out travel within noise, but a "
                                                           f"kinematically consistent rotation is measured ({rs['status']})")
        else:
            put("prismatic", "kinematic_closure", ABSTAIN, f"held-out closure unresolved ({cams_txt(pcl.get('heldout') or {})})")
    # -------------------------------------------------- assembly geometry (independent of fit residuals)
    itf = asm.get("interface") or {}
    hf, hfit = asm.get("hinge_field") or {}, asm.get("hinge_fit") or {}
    # hinge_plausibility returns status OK only on an observed interface (attachment_evidence with min_cameras)
    itf_ok = hfit.get("status") == "OK" and (not itf or (itf.get("status") == "OK" and (
        itf.get("n_cameras") is None or itf["n_cameras"] >= c["interface_min_cameras"])))
    d10, half = hfit.get("d10_to_interface_m"), hfit.get("object_half_diag_m")
    ratio = float(d10) / float(half) if (d10 is not None and half) else None
    A["revolute"]["measurements"]["hinge"] = dict(fit_d10_to_interface_m=d10, object_half_diag_m=half,
                                                  ratio_to_half_diag=ratio, fit_verdict=hfit.get("verdict"),
                                                  field_verdict=hf.get("verdict"), interface_reliable=itf_ok,
                                                  interface_n_cameras=itf.get("n_cameras"),
                                                  translation_like=translation_like,
                                                  restricted_refit=None if not rr else dict(
                                                      origin=rr.get("origin"), axis=rr.get("axis"),
                                                      axis_source=rr.get("axis_source"),
                                                      net_rotation_deg=rr.get("net_rotation_deg"),
                                                      heldout=(rr.get("heldout") or {}).get("verdict"),
                                                      camera_rotation=(rr.get("camera_rotation") or {}).get("verdict"),
                                                      supported=(rr.get("supported") or {}).get("verdict"),
                                                      plausible=refit_ok))
    if not itf_ok or hfit.get("status") != "OK":
        put("revolute", "assembly_geometry", ABSTAIN, "observed interface unavailable / single camera: hinge "
                                                      "plausibility ABSTAIN (never a bounding-box veto)")
    elif hfit.get("verdict") == "SUPPORTED":
        put("revolute", "assembly_geometry", PASS, f"fitted hinge line {_f(d10)} m from the observed interface")
    elif rs["camera_confirmed"] and hf.get("verdict") == "SUPPORTED":
        put("revolute", "assembly_geometry", PASS, "the fitted hinge is off the interface but the camera-confirmed "
                                                   "rotation's own hinge line lies on it")
    elif hfit.get("verdict") == "CONTRADICTED":
        why = (f"fitted hinge {_f(d10)} m from the observed interface = {_f(ratio)} x the object half-diagonal "
               f"{_f(half)} m: no interface point within 3 sigma of the hinge line")
        r_closes = ((kcand.get("revolute") or {}).get("heldout") or {}).get("verdict") == PASS
        if rs["camera_confirmed"] and not rs.get("via_refit_hinge") and r_closes:
            put("revolute", "assembly_geometry", ABSTAIN, why + "; but the cameras' rotations close the measured 3D "
                                                          "travel about THIS hinge and it closes the held-out blocks: "
                                                          "an independently supported external pivot, not rejected")
        elif refit_ok:
            put("revolute", "assembly_geometry", FAIL, why + "; a training-only restricted refit hinge on the observed "
                                                       "interface closes the held-out travel and the cameras' rotations "
                                                       "(fitted geometry invalid, revolute not excluded)",
                hard=False, code="HINGE_ASSEMBLY_CONTRADICTED")
        else:
            put("revolute", "assembly_geometry", FAIL, why + f" (rotation {rs['status']}: no kinematically consistent "
                                                       "rotation supports this hinge)", hard=True,
                code="HINGE_ASSEMBLY_CONTRADICTED")
    else:
        put("revolute", "assembly_geometry", ABSTAIN, f"hinge vs interface {hfit.get('verdict')}")
    g = asm.get("guide") or {}
    if g.get("verdict") == "GUIDE_ALIGNED":
        put("prismatic", "assembly_geometry", PASS, f"observed interface is an elongated guide along the slide "
                                                    f"({g.get('angle_deg')} deg)")
    else:
        put("prismatic", "assembly_geometry", ABSTAIN, g.get("reason") or f"guide {g.get('verdict', g.get('status'))}")
    # -------------------------------------------------- contact / material-point path
    cont = rob.get("contact") or {}
    disc = cont.get("discrimination") or {}
    for k in KINDS:
        pc = ((cp or {}).get("per_candidate") or {}).get(k) or {}
        if disc.get("status") == "OK" and disc.get("rejected") == k:
            put(k, "contact_material_path", FAIL, "confirmed contact segments contradict this candidate on held-out "
                                                  "rows while the other explains them", hard=True,
                code="CONTACT_CONTRADICTS_CANDIDATE")
        elif pc.get("status") == FAIL:
            put(k, "contact_material_path", FAIL, f"sticking segments {pc['failing_segments']}: measured TCP path "
                                                  "curvature resolved against the candidate's prediction", hard=True,
                code="CONTACT_PATH_CONTRADICTED")
        elif pc.get("status") == PASS:
            put(k, "contact_material_path", PASS, f"sticking segments {pc['passing_segments']} follow the predicted "
                                                  "material-point path within resolution")
        else:
            put(k, "contact_material_path", ABSTAIN, "no resolved sticking-segment geometry "
                                                     f"(modes {cont.get('contact_mode_assumption')})")
    # -------------------------------------------------- held-out RGB-D (same blocks, same tracks)
    pref = ho.get("preference") if ho.get("status") == "OK" else None
    if sep.get("status") == "INDISTINGUISHABLE" or not sep.get("status"):
        for k in KINDS:
            put(k, "heldout_rgbd", ABSTAIN, f"R/P predictions {sep.get('status', 'not evaluated')} (median "
                                            f"{sep.get('median_block_separation_over_sigma')} sigma): NONDISCRIMINATIVE")
    elif pref in KINDS:
        other = "prismatic" if pref == "revolute" else "revolute"
        put(pref, "heldout_rgbd", PASS, f"held-out blocks prefer it (CI {(ho.get('bootstrap') or {}).get('ci')})")
        put(other, "heldout_rgbd", FAIL, "held-out blocks prefer the other candidate", code="HELDOUT_WORSE")
    else:
        for k in KINDS:
            put(k, "heldout_rgbd", ABSTAIN, f"held-out preference {ho.get('preference') or ho.get('status')}")
    # -------------------------------------------------- 3D force (supporting only)
    fs = force_support(rob.get("force_guided"))
    for k in KINDS:
        A[k]["checks"]["force_support"] = dict(verdict=fs["per_candidate"][k], reason=fs.get("reason"))
    shared = dict(rotation_status=rs, moving=bool(moving), n_moving_proposal=n_mov, net_translation_m=trans,
                  translation_null_q95_m=tnull, support_noise_ratio=noise_ratio, support_reliable=bool(reliable),
                  implied_min_hinge_rotation_deg=imp, rotation_upper_bound_deg=ub, minimum_detectable_rotation_deg=mdr,
                  plausible_hinges_excluded=bool(hinges_excluded), camera_consensus=cc or None, force=fs,
                  kinematic_closure=kcand or None, restricted_refit_plausible=bool(refit_ok),
                  heldout=dict(preference=pref, separation=sep.get("status"),
                               median_sigma=sep.get("median_block_separation_over_sigma")))
    for k in KINDS:
        A[k]["n_independent_camera_views"] = (cc or {}).get("n_reliable")
        A[k]["n_heldout_blocks"] = ho.get("n_heldout_blocks")
    return dict(candidates=A, shared=shared)


# ============================================================================================ evidence bundle (8)
BUNDLE_SCHEMA = "forceartgs.physical_evidence_bundle/v2"          # v2: + rigid-motion closure (v1 bundles are stale)
BUNDLE_FILES = ("per_camera_motion.json", "contact_path_evidence.json", "kinematic_closure.json", "bundle_manifest.json")


def write_bundle(out_dir, camera, contact_path, *, inputs: dict, provenance: dict, closure: dict | None = None) -> Path:
    """Persist the evidence-only bundle every selector stage (v2, B1, B3, offline) reads. Append-only: refuses to
    overwrite an existing bundle."""
    d = Path(out_dir)
    if (d / "bundle_manifest.json").exists():
        raise FileExistsError(f"evidence bundle already exists (append-only): {d}")
    d.mkdir(parents=True, exist_ok=True)
    (d / "per_camera_motion.json").write_text(json.dumps(_jsonable(camera), indent=1))
    (d / "contact_path_evidence.json").write_text(json.dumps(_jsonable(contact_path), indent=1))
    (d / "kinematic_closure.json").write_text(json.dumps(_jsonable(closure or dict(
        status="NOT_COMPUTED", reason="no closure inputs")), indent=1))
    if closure:
        from .kinematic_closure import write_closure_csv
        write_closure_csv(d / "kinematic_closure_per_camera.csv", closure)
    man = dict(schema=BUNDLE_SCHEMA, selector_code_sha256=selector_code_sha256(), inputs=inputs,
               provenance=_jsonable(provenance))
    (d / "bundle_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    return d


def load_bundle(d) -> dict:
    d = Path(d)
    missing = [f for f in BUNDLE_FILES if not (d / f).is_file()]
    if missing:
        raise FileNotFoundError(f"physical evidence bundle incomplete at {d}: missing {missing} (rebuild it with "
                                "force_guided_selection.ensure_evidence_bundle; the selector never silently defaults "
                                "camera / contact evidence)")
    man = json.loads((d / "bundle_manifest.json").read_text())
    if man.get("schema") != BUNDLE_SCHEMA:
        raise ValueError(f"evidence bundle schema {man.get('schema')} != {BUNDLE_SCHEMA} at {d} (stale: rebuild it)")
    return dict(camera=json.loads((d / "per_camera_motion.json").read_text()),
                contact_path=json.loads((d / "contact_path_evidence.json").read_text()),
                closure=json.loads((d / "kinematic_closure.json").read_text()), manifest=man, dir=str(d))


def write_decision_reports(out_dir, decision) -> None:
    """candidate_assessments.json + selection_trace.json next to a decision (append-only files are the caller's
    responsibility: out_dir is a new version directory)."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    dj = decision if isinstance(decision, dict) else decision.to_json()
    (d / "candidate_assessments.json").write_text(json.dumps(_jsonable(dj.get("candidate_evidence")), indent=1))
    trace = dict(working_motion_model=dj["working_motion_model"], physical_joint_status=dj["physical_joint_status"],
                 physical_confidence=dj.get("physical_confidence"), decision_basis=dj.get("decision_basis"),
                 underlying_diagnosis=dj.get("underlying_diagnosis"), decision_path=dj.get("decision_path"),
                 rejected_candidates=dj.get("rejected_candidates"),
                 winner_checks={n: v for n, v in ((dj.get("candidate_evidence") or {}).get(
                     dj["working_motion_model"], {}).get("checks") or {}).items()},
                 physically_identified=dj["physical_joint_status"].startswith("IDENTIFIED_"),
                 working_model_is_approximation=dj["working_model_is_approximation"],
                 physics_joint_export_ready=dj["physics_joint_export_ready"],
                 leave_one_camera_out=((dj.get("camera_evidence") or {}).get("leave_one_camera_out")),
                 camera_votes=((dj.get("camera_evidence") or {}).get("votes")),
                 failure_codes=dj.get("failure_codes"))
    (d / "selection_trace.json").write_text(json.dumps(_jsonable(trace), indent=1))
