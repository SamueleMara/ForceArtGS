# CODEX P0 CORRECTION — Enforce rigid-motion closure before REVOLUTE vs PRISMATIC selection

**Task:** Fix the *actual* ForceArtGS selector, not another report or revised verbal rule. This document **supersedes the incomplete hinge/camera decision rules** in `FORCEARTGS_CODEX_UNIFIED_PHYSICAL_JOINT_DECISION.md` wherever they conflict. Implement, run the tests, and validate on cached real objects **in the same live B3 decision path used by production**.

**Repo:** `SamueleMara/ForceArtGS`, `multimodal-tcp-contact`. Public baseline inspected: `3f93fecd3335b2feff32485c632445ec7ff9548f`. The server has later uncommitted changes: **inspect `git status`, `git diff`, and the actual server modules before editing**; do not overwrite or disregard that patch. Do not interrupt running jobs. Do not invent a successful validation.

## 0. The concrete error and the missing invariant

The previous patch can call a hinge *not decisively remote* until an arbitrary **10× object-half-diagonal threshold**, then promote a camera vote to "rotation confirmed" when the measured angle merely exceeds a noisy static-track null. That is wrong: **a physically possible revolute explanation must satisfy one single rigid transformation connecting its rotation, hinge, and measured 3D point displacement**.

For example, according to the server's reported saved-data audit:

| Scene and view | Claimed camera net rotation | Observed relative travel | Fitted hinge/interface | Angle compatible with travel and remote hinge |
|---|---:|---:|---:|---:|
| `dog`, cam_001 | ~46° | ~5.6 cm | ~1.89 m (~5.2× half diagonal) | ~1.7° |
| `dog`, cam_002 | ~16° | ~5.9 cm | ~1.89 m | ~1.8° |
| `robot_dog`, cam_001 | ~43° | ~4.7 cm | ~2.29 m (~6.8× half diagonal) | ~1.2° |
| `robot_dog`, cam_002 | ~38° | ~7.1 cm | ~2.29 m | ~1.8° |
| `red_fridge` | rotation and travel imply a ~27–45 cm pivot radius | real door arc | hinge ~6 cm from interface | physically compatible (verify per-frame residuals) |

**These values are observations reported by Codex, not independently reloaded here. Verify raw units, frames, camera tracks, point-to-axis distances, and intervals before treating them as acceptance evidence.** The interface distance is **not** identical to the radial distance from the fitted hinge to every moving track or TCP. Always calculate the latter from the actual 3D point positions.

A "46° camera rotation" with a far hinge *cannot* be counted as a valid revolute confirmation if, under the same point set and time interval, the implied material-point displacement is much larger than the observed ~5.6 cm. The large apparent rotation then indicates **inconsistent/noisy camera rigid motion**, not evidence that the object is hinged.

**Mandatory invariant:** never label a camera as confirming a *physical revolute candidate* unless its rotation, that candidate's axis/hinge, and observed base-relative displacement jointly satisfy the rigid-body kinematic equation, within uncertainty and on the **same timestamps and correspondences**.

## 1. Exact math — NOT a heuristic pivot-size vote

Use existing base-relative 3D moving-support points `X_{c,k,i}^a`, `X_{c,k,i}^b` (track `i` in camera `c`, interval `k`, measured at both endpoints), their depth/track uncertainty, the camera's estimated interval rigid rotation `R^{cam}_{c,k}`, the fitted REVOLUTE axis `a_R` and hinge-line point `o_R`, and the PRISMATIC axis `a_P`. **Use the same point samples for all comparisons**. Do not compare a net angle over the clip to a displacement measured on only one smaller subinterval.

For revolute rotation about a *fixed hinge line*, with `R_a(Δq)` the Rodrigues rotation around the unit axis `a_R`:

```
ΔX_obs(c,k,i) = X_b(c,k,i) - X_a(c,k,i)
ΔX_R(c,k,i; Δq, o_R, a_R) = [R_a(Δq)-I] [X_a(c,k,i)-o_R]
ΔX_P(c,k,i; Δq_P, a_P) = a_P * Δq_P
ε_R = ΔX_obs - ΔX_R
ε_P = ΔX_obs - ΔX_P
```

The pure-revolute constraint also requires **no unexplained component along the hinge axis**: `a_R^T ΔX_obs≈0`; the distance of each track to the fitted hinge axis must remain constant within its uncertainty. These checks are *necessary but not sufficient*; **full vector displacement closure is the primary test**. For translation, check coherent common displacement along a stable axis, with no meaningful base-relative rotation.

For a point at radial distance `r_i=||a_R × (X_a-o_R)||`, and chord displacement magnitude `d_i`, an admissible rotation must obey:

```
d_i ≈ 2*r_i*abs(sin(Δq/2))       (only for a pure fixed-axis revolute, full 3D chord)
Δq_implied(i) = 2*asin(clip(d_i/(2*r_i), 0, 1))
```

This scalar diagnostic is **not** the decision by itself: it loses displacement direction, is unstable for noisy/incomplete points, and must not silently use the interface distance as `r_i`. Use the vector closure on many spatially distinct tracks, same source frames, same base frame, and robust spatial-block statistics.

Perform **two distinct closure tests**:

1. **Camera rotation plausibility:** insert each independently measured `ΔR_cam(c,k)` (or its projection onto the **same fitted R axis**, explicitly recording axis disagreement) into the R displacement equation. Does that claimed camera rotation actually reproduce measured 3D moving-part travel? If not, mark this camera/interval `CAMERA_ROTATION_KINEMATICALLY_INCONSISTENT`; it **cannot vote for R**. A rotation beating its empirical noise null is NOT sufficient.
2. **Candidate R physical fit:** using the fitted `Δq_R(t)` and fitted hinge, test whether the frozen R candidate closes the measured 3D moving-support displacement in held-out intervals. This can fit well for an *extremely distant hinge with tiny Δq*; in that case, the candidate is **translation-like/remote-hinge-degenerate**, not automatically a real revolute joint. The R fit must also be credible relative to an observed hinge/interface and have independent evidence of material rotation.

Important: A camera's reported `ΔR_cam` may have a very different axis from the R candidate. Compare the full axis-angle rotation first. Never "explain" a wrong 46° rotation by silently replacing it with the candidate's ~1.7° fitted angle. Report **both** and their inconsistency.

### Residuals and uncertainty

- Use per-track camera 3D positional covariance/noise or existing `PointTable.S` and appropriate endpoint covariance. Account for shared base-motion-fit uncertainty and correlated tracks by **spatial clusters and temporal block bootstrap**, not by pretending thousands of tracks are independent.
- Report per-camera/per-block: `n_valid_tracks`, spatial clusters, observed travel median/p90, candidate-predicted travel median/p90, full-vector residual RMSE/median/P95, normalized χ² or robust z, observed/expected rotation, fitted radial distance, per-camera axis agreement, confidence/null, and whether the mismatch is resolvable.
- Provide statuses `PASS | FAIL | ABSTAIN`: `ABSTAIN` if correspondence, timestamps, base-frame alignment, estimated covariance or support is inadequate. A large mismatch **well beyond measured noise** is `FAIL`, not `WEAK`.
- Compare P and R on paired point/time masks with the existing held-out split; never rank on a candidate-specific convenient subset.
- Report `hinge_fit` and `hinge_field` plausibility using actual interface points and uncertainty. **Remove any "10 half-diagonals" permissive cutoff and any rule where camera rotation votes can override independently failed physical hinge/trajectory constraints.** A remote hinge cannot become physically certified just because two cameras report large angles.
- Hinge distance to interface is context and physical evidence, **not an absolute universal law**: if a genuine external pivot has independent observed assembly support, test it; do not reject all external hinges by fiat.

## 2. Camera voting: count physically coherent rotation, not merely above-null rotation

Repair `selection_admissibility.per_camera_motion`, `camera_balanced_rotation`, and `selection_v2.run_selection_v2` (names may have changed on server).

A camera may cast an **R-confirming** vote only if ALL are true:

- Enough reliable base-relative tracks in spatially independent clusters, across the correct intervals;
- Its measured rotation is distinguishable from its own empirical static/noise null and the axis is stable;
- Its rotation is **kinematically compatible** with the observed moving-support displacement and the proposed physical hinge (vector closure);
- Its evidence does not fail independent material-point/contact-path or assembly geometry checks.

`rotation_detected=True` *alone* must never certify a revolute joint. A camera failing closure is `INCONSISTENT_ROTATION` (or `ABSTAIN` if underpowered), **not** a positive vote; do not inflate P evidence by reusing the same tracks as independent support. When a camera's angle exceeds its null but closure fails, preserve original angle, CI, null, and exact reason, then discount that rotation in both the final selection and the aggregated confidence.

Assess camera **translation independently of rotation-estimation success**. A noisy or unobservable rotation axis does not disqualify an otherwise reliable measurement of translation.

A two-camera majority is **not sufficient** when both cameras are contaminated. First require each camera's own kinematic closure; then combine independent evidence. Also report leave-one-camera-out sensitivity and actual per-camera error/covariance. Do not use pooled track count as voting weight.

## 3. Physical REVOLUTE vs PRISMATIC comparison and mandatory working decision

Evaluate both candidates independently, and call ONE shared comparator in `physical_selection.py`, normal v2, `force_guided_selection` B1/B2/B3, offline reselect and final authority handoff. **No early R return; no fallback `if rotation_detected: revolute`; no code path may bypass physical closure.**

**REVOLUTE is physically supported only with** (a) reliable base-relative rotation, (b) rotational vector displacement closure for the fitted/plausible hinge, (c) coherent material point trajectories where sticking is known, (d) plausible hinge/assembly location or independently supported external pivot, and (e) held-out R fit compatible with physical constraints.

**PRISMATIC is physically supported with** (a) stable 3D translation relative to the base across cameras/intervals, (b) a consistent linear sliding axis and low residual actual part rotation, (c) linear contact path in intervals truly in stick mode, when applicable, (d) equal-mask held-out P fit, and (e) 3D force alignment as supporting evidence when genuinely discriminative.

**Decision ranking**:

1. Verified physical contradictions (full displacement closure; reliable assembly/hinge constraint; valid contact geometry) exclude a candidate from **certification**. A failed camera rotation vote must not override this.
2. Compare independent positive P/R evidence. For `dog`, `robot_dog`, and `storage`, reliable coherent translation plus an R hinge that is both remote/unsupported and inconsistent with rotation/displacement -> **working PRISMATIC**, regardless of pooled `rotation_detected` or near-equal held-out visual residual.
3. For genuine `red_fridge`/other doors, a rotation that closes observed displacement around a plausible hinge -> **working REVOLUTE**. Force tangent alignment does not make a genuine hinge prismatic.
4. Held-out fair P/R fit resolves genuine ties only between physically plausible hypotheses; force direction is secondary and **never a hard joint-type veto on its own**.
5. **Always produce `working_motion_model ∈ {prismatic, revolute}`.** If both are inconsistent or underpowered, choose the deterministic best *working approximation* from relative motion evidence and held-out fit, with `physical_joint_status=TYPE_UNOBSERVABLE`, `physics_joint_export_ready=false`, full failure diagnostics. Never return `none` as the working articulated type. Do not invent a credible physical joint or q(t) where there is no measurable movement; an output placeholder is not export certification.

**Avoid a new inverse problem:** do not estimate a hinge only from each camera's displacement/angle formula and then declare that estimated hinge matches the candidate. The fit/validation split must be maintained; assess the *existing candidate's frozen hinge* against independently measured motion. If the R hinge is badly fitted but a credible real hinge is supported by independent tracks, allow a **diagnostic restricted R refit** near the interface on training blocks and assess on held-out blocks; do not label it P automatically solely because the original R optimizer failed. No full retraining.

## 4. Contact and force constraints (do not mix with dynamics)

- The sensor is already tared; robot-base transform is known; contact is on during the actual manipulation. **Do not request more calibration or reclassify contact.**
- Hard stick is a material-point constraint only on intervals explicitly declared `stick_hard` (or appropriately uncertainty-modeled `stick_soft`). If the TCP slides across the surface, **its trajectory is not the path of a fixed material point**, so an arc/line contact-path test must abstain. RGB-D material tracks can still test R/P rigid motion without sticking TCP.
- Apply `F_W(t) ∈ R³` transformed from the measured robot data **only in joint selection**. Compute aligned 3D force-vs-EE and force-vs-candidate linear velocities; if both candidate directions are nearly equal, state `FORCE_NONDISCRIMINATIVE`. An opposing force during braking must not be a veto on P. **Do not use torque/full wrench, inertia, damping, friction, PINN or PhysX.**
- Keep contact/force/track time alignment explicit: source row, RGB-D frame, timestamp, camera, contact mode, moving track IDs, matched force and TCP rows. Do not broadcast full-length `F` against training-split `q` or concatenate distinct stick anchors.

## 5. Production wiring and stale-cache prevention (P0)

- `selection_v2` computes and serializes the camera/interval rigid-motion closure evidence, both candidate assessments and full decision trace on immutable training/held-out partitions.
- `force_guided_selection.reselect()` must read that evidence. Production `B1`, `B2`, and **B3** use the **same** checks and comparator; B3 adds only the legitimate discriminative force evidence. B0 stays historical for comparison. Missing new evidence must **fail or rebuild**, never fall back silently to the old R-first rule.
- `pipelines/joint_aware_reconstruction.py` must consume corrected **B3** under `--force-guided-selection`; assert final working type matches the selected axis, q trajectory and `JointAuthority`. Correct new-selection trace must remain in the final selection.
- Version live production selector caches on relevant source hashes (`physical_selection.py`, `selection_admissibility.py`, `motion_field.py`, `rotation_observability.py`, `selection_v2.py`, `force_guided_selection.py`, caller), resolved config, cached data and camera/force/time maps. Prior cache entries without these hashes are stale. Preserve historical artifacts append-only.
- Verify no active SLURM tasks are interrupted; run offline selection on immutable saved observations.

## 6. Mandatory tests — this is an implementation task, not only a theoretical diagnosis

### Exact synthetic kinematic tests (no GT labels as selection input)

- `KC01`: 46° camera rotation about a 1.89-m-radius hinge predicts ~1.48-m displacement for the tested material point, incompatible with a 0.056-m observed displacement under small positional noise => camera `INCONSISTENT_ROTATION`; revolute cannot win.
- `KC02`: 16° and 1.89-m radial distance vs 0.059-m observed displacement => inconsistent rotation.
- `KC03`: 43° and 2.29-m radial distance vs 0.047-m travel => inconsistent rotation.
- `KC04`: 38° and 2.29-m radial distance vs 0.071-m travel => inconsistent rotation.
- `KC05`: realistic fridge/door 3D points rotated around a 0.27–0.45-m-radius hinge, placed close to the observed interface, pass full-vector closure => revolute; tangential force cannot change it to P.
- `KC06`: perfect P translation (including camera-specific depth noise and one spurious camera rotation) => P, with no manually named object branch.
- `KC07`: true R rotation with an erroneous **fitted** remote hinge -> report R fit invalid, but allow a physically plausible, **training-only** restricted R refit; do not declare P without assessing R evidence.
- `KC08`: known base nudge + true P motion => after base-frame compensation P; world-frame rotation/translation must not contaminate closure.
- `KC09`: insufficient spatial clusters, unaligned timestamps or missing uncertainty => `ABSTAIN`, not false FAIL/PASS; choose deterministic working type with LOW confidence.
- `KC10`: exact same points, time intervals and holdouts are used to compare P and R; force sync mismatches error clearly.
- `KC11`: two noisy cameras agreeing on large fake angles but violating rigid-motion closure cannot jointly certify R.
- `KC12`: both candidate assessments fail => still return a working P/R, report `TYPE_UNOBSERVABLE`, no export-ready certification.
- `KC13`: only R passes closure/hinge; P fails independent translation checks => R.
- `KC14`: only P passes translation; R fails closure or hinge => P.
- `KC15`: a legitimate externally hinged motion with independent geometric evidence must not be hard-rejected by a simplistic half-diagonal radius rule.
- `KC16`: track swap/outlier/edge contamination: independent per-camera rigid fit gates and robust clusters prevent rotation certification.

### Production/cache/data acceptance

- `KC17`: same storage run from cached RGB-D observations: **final production B3** reports P, full trace, expected R contradiction. No manual GT label in selector.
- `KC18`: same real `dog` and `robot_dog`: output P *only if measured vector-closure + reliable translation evidence confirms the reported findings*; include the claimed 46°/16° and 43°/38° camera angle-vs-displacement diagnostics in reports.
- `KC19`: `red_fridge` remains R if validated by actual hinge/rotation displacement closure; show its residual and hinge-to-interface offset, not just label.
- `KC20`: rerun **all ten cached objects** with both patched v2 and patched B3; output before/after type, per-camera closure metrics, hinge/interface, P/R paired heldout, confidence, failures; explain every change. Count any missing saved object as missing, not pass.
- `KC21`: after a selector code or config change, existing `v000` cache is invalid; live B3 recalculates and exports the new decision.
- `KC22`: `st_select_v2 -> final B3 -> st_authority` produces matching joint type/axis/q on saved P and R fixtures.

No new AllTracker, 3DGS training, PINN, dynamics fit, PhysX or synthetic data capture for this repair.

## 7. Required outputs and stop conditions

Produce **only after running code**:

1. Source diff with updated modules and `git diff --stat` and commit/worktree SHA.
2. Runnable pytest output for `KC01`–`KC22`; record any skipped tests and why.
3. `kinematic_closure_per_camera.csv` and `candidate_physical_comparison.json` per real scene, containing full 3D residuals, support/uncertainty, fitted hinge radial distances, camera angles, motion vectors and classification decisions.
4. A ten-object summary, before/after patched v2 and final B3, `working_motion_model`, `physical_joint_status`, `physics_joint_export_ready`, and candidate contradictions.
5. A *real*, cached-data regression for dog, robot dog, storage, fridge. The test only passes when **production B3** makes the same physically justified decision as offline. Never hard-code scene IDs or known types into production logic.
6. Explicit list of still unresolved cases/weak observations. If evidence is insufficient, **always select a working P/R approximation** but do not claim physical identification.

**Reject this implementation** if any camera is credited with R solely because its angle exceeds a noise threshold, if a 5–7× remote/unsupported hinge is downgraded by an inconsistent camera vote, if final B3 bypasses closure checks, if an old cached decision is silently reused, or if both failed candidates result in `working_motion_model='none'`.
