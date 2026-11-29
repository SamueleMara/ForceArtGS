"""Candidate-independent support decided in the frame of the BASE (support_consistency.candidate_independent_support).

A base nudged by the push (a toolbox sliding a few mm while its drawer is pushed in) must not enter the moving
support; a fixed base must give exactly the previous support; a genuinely moving base must not be compensated away.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from estimotion_2part.joint_discovery.config import NoiseConfig  # noqa: E402
from estimotion_2part.joint_discovery.motion_field import PointTable, chained_intervals  # noqa: E402
from estimotion_2part.joint_discovery.support_consistency import (candidate_independent_support,  # noqa: E402
                                                                  consistency_report)
from estimotion_2part.joint_discovery.synthetic import make_scene  # noqa: E402

OLD = dict(base_compensation=False, relative_span_fraction=0.0)


def gt_track_moving(sc):
    return np.asarray(sc.gt_moving, bool)


def scene(**kw):
    """The noise model is the one MEASURED on the real toolbox (depth sigma 0.58 mm + 1.16 mm/m^2 z^2, from its truly
    static tracks) while its case slid 5-8 mm; the synthetic scene uses the same noise level."""
    args = dict(kind="prismatic", seed=4, T=24, n_static=400, n_moving=120, sigma_z=0.0008, sigma_px=0.3,
                max_disp_m=0.2)
    args.update(kw)
    noise = NoiseConfig(sigma_px=0.3, sigma_depth_m0=0.00058, sigma_depth_m2=0.00116, calibrate_from_static_core=False)
    return make_scene(**args), noise


NUDGE = dict(translation=[0.0, -0.012, 0.0], rotation_deg=0.6, axis=[0, 0, 1], center=[0.15, 0.1, 0.05])


class BaseFrameSupport(unittest.TestCase):
    def test_nudged_base_leaves_the_moving_support(self):
        sc, noise = scene(base_drift=NUDGE)
        gt = gt_track_moving(sc)
        old = candidate_independent_support(sc.obs, noise, **OLD)
        new = candidate_independent_support(sc.obs, noise)
        base_in_old = float(old["M_proposal"][~gt].mean())
        base_in_new = float(new["M_proposal"][~gt].mean())
        self.assertGreater(base_in_old, 0.2, "the scene must reproduce the failure: base wobble passes the noise test")
        self.assertLess(base_in_new, 0.02)
        self.assertGreater(float(new["M_proposal"][gt].mean()), 0.9)
        b = new["base_compensation"]
        self.assertTrue(b["applied"], b["reason"])
        self.assertGreater(b["excursion_m"], 0.006)
        self.assertLess(b["excursion_m"], 0.03)

    def test_nudged_base_no_longer_reads_as_a_second_rigid_group(self):
        sc, noise = scene(base_drift=NUDGE)
        tab = PointTable(sc.obs, noise, sc.calibs)
        bnd = [0, 4, 8, 12, 16, 20, 23]
        new = candidate_independent_support(sc.obs, noise)
        ivs = chained_intervals(tab, new["M_proposal"].astype(float), bnd, noise, None, refine_2d=False)
        rep = consistency_report(sc.obs, tab, new, ivs)
        self.assertFalse(rep["inconsistent"], rep["inconsistency_flags"])
        moved = sum(np.linalg.norm(iv.translation_vec_m) for iv in ivs if iv.status == "OK")
        self.assertGreater(moved, 0.15, "interval fits follow the drawer (0.2 m), not the base")

    def test_fixed_base_is_bit_identical_to_the_previous_rule(self):
        for kind in ("prismatic", "revolute"):
            sc, noise = scene(kind=kind)
            old = candidate_independent_support(sc.obs, noise, **OLD)
            new = candidate_independent_support(sc.obs, noise, relative_span_fraction=0.0)
            self.assertFalse(new["base_compensation"]["applied"], new["base_compensation"]["reason"])
            for k in ("S_core", "M_proposal", "U"):
                np.testing.assert_array_equal(old[k], new[k], err_msg=f"{kind} {k}")

    def test_relative_cut_keeps_the_revolute_part(self):
        sc, noise = scene(kind="revolute", max_angle_deg=40)
        gt = gt_track_moving(sc)
        old = candidate_independent_support(sc.obs, noise, **OLD)
        new = candidate_independent_support(sc.obs, noise)
        self.assertGreater(new["M_proposal"][gt].sum(), 0.85 * old["M_proposal"][gt].sum())
        self.assertFalse((new["S_core"] & ~old["S_core"]).any(), "the relative cut demotes to U, never to S")

    def test_genuinely_moving_base_is_not_compensated(self):
        big = dict(NUDGE, translation=[0.0, -0.08, 0.0], rotation_deg=0.0)
        sc, noise = scene(base_drift=big)
        new = candidate_independent_support(sc.obs, noise)
        b = new["base_compensation"]
        self.assertFalse(b["applied"], "an 8 cm base motion is not a nudge (no static core at all, or > 25 % of the part)")

    def test_disabled_and_reported(self):
        sc, noise = scene(base_drift=NUDGE)
        off = candidate_independent_support(sc.obs, noise, base_compensation=False)
        self.assertEqual(off["base_compensation"]["status"], "DISABLED")
        on = candidate_independent_support(sc.obs, noise)
        self.assertTrue(on["rule"]["base_compensation"]["applied"])
        self.assertIn("IN THE BASE FRAME", on["rule"]["span"])
        self.assertEqual(len(on["base_compensation"]["per_frame_rotation_deg"]), sc.obs.frame_map.T)


if __name__ == "__main__":
    unittest.main()
