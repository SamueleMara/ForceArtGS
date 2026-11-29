"""Frozen-joint q(t) extension measured RELATIVE TO THE BASE (frozen_joint_extension step 6).

A base nudged by the push (the toolbox / fridge / boxes slide 5-10 mm while the part is pushed) puts that nudge into a
world-frame q. The extension estimates the base's rigid motion per frame from the static tracks and solves q in the
base frame: q is then the part's pose relative to its base, on every frame. A fixed base changes nothing.
"""
import numpy as np
import pytest

from estimotion_2part.joint_discovery.frozen_joint_extension import extend_authority
from estimotion_2part.joint_discovery.integration_contract import CameraEntry, JointAuthority
from estimotion_2part.joint_discovery.observations import FrameMap, TrackObservations
from estimotion_2part.joint_discovery.rigid_kinematics import A_joint


def _smooth(T, a=20, b=60):
    s = np.clip((np.arange(T) - a) / float(b - a), 0, 1)
    return 3 * s ** 2 - 2 * s ** 3


def _rotz(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _scene(jt, drift_m=0.0, drift_deg=0.0, noise=0.0015, T=80, clip=(25, 50), seed=1):
    """Moving part on a frozen joint + a static base; the WHOLE object (base and part) is nudged rigidly by
    drift_m along x and drift_deg about z (about the base centre) with the push profile."""
    rng = np.random.default_rng(seed)
    u = np.array([1.0, 0.0, 0.0]) if jt == "prismatic" else np.array([0.0, 0.0, 1.0])
    o = np.array([0.3, 0.0, 0.0]) if jt == "revolute" else np.zeros(3)
    prof = _smooth(T)
    q_rel = (0.02 + 0.25 * prof) if jt == "prismatic" else (0.1 + 0.8 * prof)
    ref = clip[0]
    qa = q_rel - q_rel[ref]                                                # TRUE relative joint coordinate, gauged
    Xc = o + np.c_[rng.uniform(0.25, 0.6, 80), rng.uniform(-0.1, 0.1, 80), rng.uniform(-0.3, 0.3, 80)]
    Xs = rng.uniform(-0.4, 0.4, (150, 3)) + np.array([0.2, 0.6, 0.0])      # the base (static part of the object)
    ctr = np.array([0.2, 0.4, 0.0])
    D = [(_rotz(np.radians(drift_deg) * (p - prof[ref])), np.array([drift_m * (p - prof[ref]), 0, 0])) for p in prof]
    nudge = lambda t, x: (x - ctr) @ D[t][0].T + ctr + D[t][1]          # noqa: E731
    A = np.asarray(A_joint(jt, u, o, qa), float)
    trk, tim, xw = [], [], []
    for i, X in enumerate(Xc):
        for t in range(T):
            trk.append(i)
            tim.append(t)
            xw.append(nudge(t, A[t, :3, :3] @ X + A[t, :3, 3]) + rng.standard_normal(3) * noise)
    for j, X in enumerate(Xs):
        for t in range(T):
            trk.append(80 + j)
            tim.append(t)
            xw.append(nudge(t, X) + rng.standard_normal(3) * noise)
    xw = np.asarray(xw)
    M, N = len(trk), 80 + len(Xs)
    rgbd = np.arange(T)
    fm = FrameMap(rgbd, 2 * rgbd, 2 * rgbd / 50.0, provenance="synthetic")
    obs = TrackObservations(["cam_001"], fm, cam=np.zeros(M, int), track=np.array(trk), time=np.array(tim),
                            uv=np.zeros((M, 2)), uv_conf=np.ones(M), uv_valid=np.ones(M, bool), z=np.ones(M),
                            depth_valid=np.ones(M, bool), depth_edge=np.zeros(M, bool), mask_valid=np.ones(M, bool),
                            x_w=xw, track_camera=np.zeros(N, int), track_local_id=np.arange(N),
                            track_query_time=np.zeros(N, int))
    # the parent authority is a WORLD-frame fit (fixed base), as the discovery fit is: q carries the nudge
    if jt == "prismatic":
        q_world = qa + drift_m * (prof - prof[ref]) * u[0]
    else:
        q_world = qa + np.radians(drift_deg) * (prof - prof[ref])
    a, b = clip
    cams = {"cam_001": CameraEntry("cam_001", np.eye(3), np.eye(4), 640, 480, "synthetic")}
    auth = JointAuthority(joint_type=jt, axis_world=u, origin_world=o if jt == "revolute" else None,
                          q=q_world[a:b + 1].copy(), q_valid=np.ones(b - a + 1, bool), reference_time_index=0,
                          rgbd_frame_index=rgbd[a:b + 1], source_frame_index=2 * rgbd[a:b + 1],
                          timestamp_s=2 * rgbd[a:b + 1] / 50.0, cameras=cams,
                          q_sigma=np.full(b - a + 1, 0.003 if jt == "revolute" else 0.0015))
    auth.validate()
    return auth, obs, qa, q_world


@pytest.mark.parametrize("jt,drift_m,drift_deg,tol", [("prismatic", 0.01, 0.4, 0.002), ("revolute", 0.008, 1.5, 0.006)])
def test_nudged_base_q_is_relative_to_the_base_on_every_frame(jt, drift_m, drift_deg, tol):
    auth, obs, qa, q_world = _scene(jt, drift_m, drift_deg)
    r = extend_authority(auth, obs)
    assert r["status"] == "EXTENDED", r["report"].get("reason")
    bf = r["report"]["base_frame"]
    assert bf["applied"], bf["reason"]
    new = r["authority"]
    assert len(new.q) == 80
    err = np.abs(new.q - qa)
    assert err.max() < tol, f"max |q - q_relative| {err.max():.4g}"
    off = r["authority"].derived_from["q_frame"]
    assert off.startswith("BASE")
    old = extend_authority(auth, obs, base_frame=False)["authority"]
    assert np.max(np.abs(old.q - qa)) > 3 * tol, "the world-frame q carries the nudge (the effect being removed)"
    np.testing.assert_array_equal(new.axis_world, auth.axis_world)       # the joint stays frozen


@pytest.mark.parametrize("jt", ["prismatic", "revolute"])
def test_fixed_base_keeps_the_world_q_unchanged(jt):
    auth, obs, qa, q_world = _scene(jt)
    on = extend_authority(auth, obs)
    off = extend_authority(auth, obs, base_frame=False)
    assert not on["report"]["base_frame"]["applied"], on["report"]["base_frame"]["reason"]
    np.testing.assert_array_equal(on["authority"].q, off["authority"].q)
    assert on["authority"].derived_from["q_frame"].startswith("WORLD")
