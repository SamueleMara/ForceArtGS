# CODEX IMPLEMENTATION SPEC — ForceArtGS: one physically grounded REVOLUTE-vs-PRISMATIC decision

**Priority:** P0, correctness of automatic joint discovery.  
**Repository:** `SamueleMara/ForceArtGS`, branch `multimodal-tcp-contact`.  
**Baseline for auditing:** public GitHub HEAD `3f93fecd3335b2feff32485c632445ec7ff9548f` (2026-11-29) **plus the server's uncommitted Codex diff** supplied as `Pasted text(20261201-023853).txt`. **Do not assume the public commit already includes the server patch.** Start by inspecting the actual server worktree and `git diff`, preserve its changes, and use the exact installed APIs.

## 0. The task — implement this sequence, not a new algorithmic project

> 1. **Measure relative motion using independent cameras.** Is the moving part physically rotating with respect to the base, or translating without measurable rotation?
> 2. **Evaluate REVOLUTE independently:** reliable rigid rotation, plausible hinge geometry, predicted contact/material-point path, and held-out RGB-D prediction.
> 3. **Evaluate PRISMATIC independently:** coherent translation along a fixed axis, straight material-point path when sticking is established, and held-out RGB-D prediction.
> 4. **Compare only physically credible candidates first**, using held-out RGB-D observations and the measured **3D force vector** as supporting evidence.
> 5. **Always deliver one working joint type:** `revolute` or `prismatic`. Report confidence and contradictions **separately** from the required working type.

This is a **decision integration/correctness repair**. Most computations, fitted hypotheses, trajectory geometry, per-camera intervals, contact information, and force data already exist. **Reuse them; do not redesign tracking, train new Gaussian splats, introduce new dynamics, or repeat calibration.**

### Absolute scope limits

- Joint **classification** only: camera RGB-D tracks, base-relative 3D motion, existing fitted R/P candidates, object/interface geometry, measured EE/TCP position, documented material-point contact constraints, and measured **3-component force** `(Fx,Fy,Fz)`.
- **Do not use:** torque, 6D/full wrench, force moments, joint dynamics, inertia, damping, friction estimation, PINN, PhysX, SAPIEN, simulator rollout, mass, optimizer-selected dynamics parameters, or rendering scores to choose joint type.
- Do not use manual/GT joint labels as decision inputs. GT labels may be used **after decisions are frozen** for reporting only.
- **Do not re-estimate calibrated camera poses**, sensor-frame transforms or sensor tare. The sensor transform is known and the force is already tared. Do not invent contact-state detection; contact is continuously on throughout the measured interaction. **Continuous contact is not the same as a permanently sticking material point.** Use actual documented stick/sliding mode per interval. Unknown slip means abstain on *material-point* arc curvature, not classify it as a failure.
- Do not modify the G9/G10 dynamics estimator, URDF/USD physics, or start/terminal-state policies.
- Do not kill active server jobs; do not change the ongoing array in place. Validate offline on cached evidence first and write append-only reports.

## 1. Confirm the repository's existing components

Audit these files *before* writing new functions (and update line references if the server worktree differs):

| File | Existing function/data | Required change |
|---|---|---|
| `estimotion_2part/joint_discovery/motion_field.py` | `PointTable`, robust interval Kabsch/RANSAC, `chained_intervals`, shared rotation axis, per-camera intervals | Reuse; ensure camera evidence and support are independently reliable |
| `estimotion_2part/joint_discovery/rotation_observability.py` | empirical static-patch rotation null | Reuse per camera; never call null a sensor calibration or absolute ground truth |
| `estimotion_2part/joint_discovery/support_consistency.py` | S/M/U support, base compensation, secondary-motion diagnostics | Do not treat 2 nonpersistent outlier intervals as conclusive multi-part motion |
| `estimotion_2part/joint_discovery/assembly_geometry.py` | observed static/moving interface, hinge-line plausibility, guide evidence | Evaluate independently from fitted R/P residual scores |
| `estimotion_2part/joint_discovery/selection_admissibility.py` | **new server patch**, per-camera votes, candidate admissibility, contact-path errors, force direction | Repair incomplete or over-strong checks rather than cloning module |
| `estimotion_2part/joint_discovery/physical_selection.py` | `select_physical_joint`, `joint_type_choice`, `decide`, `r_failed_assess_p` | **Replace R-first/early-return choice by one symmetric candidate comparison** |
| `estimotion_2part/joint_discovery/selection_v2.py` | runs evidence generation, motion/assembly/held-out comparison | Call the same final comparator and save complete physical evidence |
| `estimotion_2part/joint_discovery/force_guided_selection.py` | `reselect`, B0/B1/B2/B3 | **Critical:** propagate the same admissibility/camera evidence into B1/B2/B3 and final B3; no silent defaults |
| `estimotion_2part/joint_discovery/multimodal_frontend.py` | TCP, contact segments, existing force transformation; `_physical_inputs` in server patch | Keep frame, clock, segment and train/held-out indexing correct |
| `estimotion_2part/joint_discovery/offline_reselect.py` | **new server patch**, cached offline comparisons | Make offline select **identical** to final production B3, including 3D force and contact evidence |
| `pipelines/joint_aware_reconstruction.py` | `st_select_v2`, `force_guided_selection`, `st_authority`, branch choice, cache | Consume single authoritative final decision and correct candidate; invalidate stale B3 caches |
| `tests/test_selection_admissibility.py`, `tests/test_joint_force_guided_selector.py` | new tests from server patch | Fix tests that currently *require* `none` or force-sign veto; add end-to-end production tests |

**Known concrete integration bug in the server diff:** `reselect()` gained `admissibility=` and `camera_balanced=`, but `force_guided_selection.run()` still invokes `B1 = reselect(v2)` and `B3 = reselect(v2, force_guided=fg)` without passing them. These defaults bypass the new physical checks. **This is P0.**

## 2. Non-negotiable decision/output contract

All *completed classifier calls* return exactly one of `revolute` / `prismatic` as `working_motion_model`, including when the evidence is conflicting or weak. A decision is not a certification.

Use the existing `PhysicalDecision` schema and add an optional structured reason payload if needed:

```json
{
  "physical_joint_status": "IDENTIFIED_PRISMATIC | IDENTIFIED_REVOLUTE | TYPE_UNOBSERVABLE",
  "working_motion_model": "prismatic | revolute",
  "selected_candidate": "prismatic | revolute | null",
  "working_model_is_approximation": true,
  "physics_joint_export_ready": false,
  "physical_confidence": "HIGH | MODERATE | LOW",
  "decision_basis": "...",
  "failure_codes": [],
  "rejected_candidates": {"revolute": ["HINGE_REMOTE_DEGENERACY"]},
  "candidate_evidence": {},
  "camera_evidence": {},
  "decision_path": []
}
```

- `selected_candidate` retains existing semantics: only set where supported/identified by the current contract; do not equate it with every working approximation unless downstream schema explicitly requires it.
- `physical_joint_status = TYPE_UNOBSERVABLE` means **low-confidence physical identification**, **not** absence of a *working* R/P branch.
- Preserve old `MODEL_INCONSISTENT`, `NO_SIGNIFICANT_MOTION`, `SUPPORT_INCONSISTENT`, etc. as *diagnostics/failure codes* (or a separate `underlying_diagnosis`), not as a reason to return `working_motion_model="none"`. Do not erase why an episode was difficult.
- When **both candidates are contradicted** or data are inadequate, still choose the best-supported **working approximation**, mark `LOW`, `physics_joint_export_ready=false`, `working_model_is_approximation=true`, `underlying_diagnosis="MODEL_INCONSISTENT"` (or relevant diagnosis), and report both sets of contradictions. If neither has *any* discriminating evidence, deterministically choose prismatic as a lower-complexity **placeholder**, explicitly tagged `FALLBACK_NO_IDENTIFIABLE_MOTION` (never certified). If one candidate is valid, never prefer a contradicted candidate.
- A software/data exception (missing file, malformed shape) must be reported honestly as `PIPELINE_ERROR`; don't fabricate measurements. If the classifier can run on partial data, emit a low-confidence working R/P type and mark absent checks `ABSTAIN`.
- `physics_joint_export_ready=true` **only** when geometry, kinematic evidence and export prerequisites actually meet existing certification gates. This flag must not be set simply because the user requires a joint label.
- Under `--working-branch-only`, hand off **the exact selected working candidate** and its own axis/q(t)/geometry. Never mix a P label with a revolute state/hinge.

## 3. Make the geometry/motion comparison genuinely symmetric

Implement **one** shared entry point, e.g. `compare_physical_joint_candidates(evidence, cfg) -> PhysicalDecision`, called by every production and offline selector. Preserve existing public wrappers, but remove paths that can choose without invoking the comparator.

### 3.1 Evidence for both models — same data, no privileged revolute branch

Construct a deterministic `CandidateAssessment` for each R/P model using the **same training/held-out split**, same moving-support points and observation timestamps:

```text
candidate: revolute | prismatic
checks: {
  camera_motion: PASS | FAIL | ABSTAIN,
  rigid_kinematics: PASS | FAIL | ABSTAIN,
  assembly_geometry: PASS | FAIL | ABSTAIN,
  contact_material_path: PASS | FAIL | ABSTAIN,
  heldout_rgbd: PASS | FAIL | ABSTAIN,
  force_support: SUPPORTS | OPPOSES | NONDISCRIMINATIVE | UNAVAILABLE
}
standardized_residuals, n_independent_camera_views, n_heldout_blocks
hard_contradictions[], weak_evidence[], uncertainty[], measurement_source[]
```

Do **not** initialize candidate rankings from `rotation_detected=True` or `hinge.status==OK`. The hinge geometry is checked **after** confirming actual rotation, but **before** accepting a revolute result. Never return early from `HINGE_UNOBSERVABLE`, `MODEL_INCONSISTENT`, `SUPPORT_INCONSISTENT`, `CONTACT_CONTRADICTS_SELECTED`, or `NO_SIGNIFICANT_MOTION` without evaluating P.

Treat the existing `consistency_report` as evidence about track quality / extra motion, not proof both R/P are false; retain a physical veto only after verifying a persistent spatially identical secondary rigid group and showing that the dominant support also fails. No new multi-part reconstruction algorithm in this task.

### 3.2 REVOLUTE check

A real hinge must be supported by *independent* evidence:

1. Relative rigid-body rotation of the **moving part against the base**, not pooled camera errors or global/base nudge. Use existing `base_compensation` and block statistics.
2. Cross-camera agreement on the finite rotation **axis and magnitude**, with uncertainty; reject rotation that appears only in low-quality cameras.
3. A hinge line geometrically compatible with the measured static/moving assembly interface, considering calibration/geometry uncertainty. Reuse `hinge_field`, `hinge_fit`, `d10_to_interface_m`, `object_half_diag_m`, and uncertainty; don't use the unphysical remote-hinge solution as positive R evidence.
4. Predicted arc/material-point contact consistency **only where sticking contact is actually established**. Use measured TCP material-point positions in a consistent frame. When slip is allowed/unknown, this check must `ABSTAIN`, not veto R.
5. Held-out RGB-D prediction of the same actual moving-part observations.

**Remote-hinge degeneracy:** the limiting R model is a translation, because `v = omega x (p-o)` can approach constant linear velocity as `|o| -> infinity` and `|omega| -> 0`. If the hinge is tens of object sizes away, the observed interface is reliable, and rotation is not independently camera-confirmed, classify the R fit as `REMOTE_HINGE_DEGENERACY` and **do not use that R fit as evidence for a real revolute joint**. Allow legitimate external hinges within independently supported interface geometry; a simple `d10 > 1*object_half_diagonal` is too rigid. Store both absolute distance and ratio, as well as reliability of the interface. An `ABSTAIN` interface is not a hard fail.

**Required storage example:** `hinge_to_interface ≈23.95 m`, `object_half_diag ≈0.64 m`, ratio ≈37.4. The alternative fitted hinge/contact radius is ≈32.1 m and drawer displacement ≈0.283 m. A remote hinge of radius 32.1 m would trace an arc with sagitta approximately `L²/(8R)≈0.312 mm`. These are **reported observations from previous Codex diagnostics**; verify saved source values and frames before using them. No hand-coded special cases or GT overrides for `storage`.

### 3.3 PRISMATIC check

Prismatic is not a default merely because the R optimizer crashed. Evaluate it as a **positive** physical hypothesis:

1. Consistent 3D support translation relative to the base, with a robust axis `a_P`. Fixed direction over time blocks; low residual rotation **after camera balancing**.
2. On informative cameras, net **translation** along `a_P` above each camera's **translation null**, irrespective of whether that camera can estimate any rotation axis.
3. Held-out RGB-D support trajectory explained by `x(t)=x0+a_P(q(t)-q0)` on the same observations used for R.
4. TCP/material-point path follows a segment parallel to the slide axis **only when sticking is documented**. For sliding contact, use the existing sliding/normal constraints as supporting evidence; do not pretend TCP is a fixed material point.
5. Measured **3D force direction** and EE velocity are consistent with the observed translation on force-active samples; report their alignment and uncertainty, but do not require always-positive `F·v` (braking/retraction may legitimately oppose motion).

A remote failed hinge + independent P translation consistency should return `working_motion_model="prismatic"`, even if the pooled R fit has a superficially smaller RGB-D loss.

### 3.4 Held-out prediction, same samples

Reuse `prediction_separation()` and `heldout_block_preference()`. Require fair masks, same camera/support groups, same time blocks and consistent uncertainty normalization. Report per-camera/per-block errors for both models and their paired difference, not just a pooled winner. If predictions are statistically indistinguishable, mark `NONDISCRIMINATIVE`; break the tie with independent geometry/rotation evidence and only then a declared parsimony preference for P. A held-out preference for R **cannot resurrect R** after the hinge/material-path evidence has physically rejected it.

## 4. Camera-balanced **relative motion** (not just a post-hoc voting cosmetic)

Existing `motion_field.py` computes intervals from pooled moving support, so cam_000+cam_005 can dominate if they supply more tracks. The server patch adds equal camera voting late, but the pooled support/initial fit can still be contaminated.

**Implement at the evidence level:**

- Start from the **same calibrated cameras** and existing track IDs; do not alter camera extrinsics.
- Compute per-camera robust 3D finite motion and quality: reliable 3D observations, RANSAC inliers, coverage, spatial-cluster support, normalized residual, edge/depth flags, static control. Each camera contributes **at most one effective vote**; inlier count is a reliability gate, not extra votes.
- Treat *translation observability* and *rotation observability* independently. A camera with no stable angular axis can still strongly vote for translation; do not discard it from the P candidate.
- `rotation`: use own empirical no-rotation null and block-bootstrap CI. A stable axis is meaningless if the rotation amplitude is indistinguishable from noise. Use sign-free axis matching among cameras with measured rotations.
- `translation`: compare per-camera translation span to its own translation noise/null and to the P axis; evaluate direction stability across blocks.
- Use the existing base-motion compensation consistently on every camera. Camera evidence must be expressed in the **base frame** when the base is nudged; the EE path must be transformed consistently if compared against moving-part relative motion.
- Add **leave-one-camera-out influence** on pooled fitted motion / selected label. A label supported only by removing clean cameras or including two bad cameras cannot be high confidence.
- Review physically implausible tracks that move much farther than the actual part. Evaluate their depth quality, temporal jumps, mask/object assignment and camera consistency before filtering. Do not reject every track by `displacement > drawer_travel`: other legitimate moving material points can have different travel, especially for hinges.
- `CAMERA_INSUFFICIENT` should lower confidence, not re-enable old `if pooled rotation: R` logic.
- Maintain a `per_camera_motion.json` report including all cameras, sample counts, track rejection reasons, rotation/translation estimates, nulls, vote, uncertainty and leave-one-camera-out impact.

**Storage regression:** if six reliable cameras support coherent translation and two noisy cameras detect spurious rotation, the decision is P despite the latter contributing 59% of raw tracks. Do not encode camera IDs or numbers in production logic; the case must emerge from measurements.

## 5. Contact/material-point path: independent candidate geometry

Reuse `contact_modes.py`, `contact_discrimination()`, `tcp_trajectory_world.npz`, the existing known base/world transform, and `selection_admissibility.contact_path_errors()`.

**Critical bugs in the server patch to fix:**

- `contact_path_errors(..., kind="revolute")` computes radius/axial deviations but `_contact_check()` does **not** currently turn a sufficiently significant revolute arc contradiction into `FAIL` independently. Add this symmetric, uncertainty-aware test.
- A prismatic contact check can currently become `PASS` merely because `kind == "prismatic"`, even without usable contact path. Missing geometric measurements should be `ABSTAIN`.
- When multiple sticking segments exist, **do not concatenate their TCP points into one fixed-material-point path** unless identical material anchor/continuous stick is proven. Compare each segment independently and combine robust statistics.
- A TCP trajectory can be straight because of robot control; do not assert micrometre-level measurement precision without recorded sensor accuracy and independent material-point correspondence.

The geometry tests use **world/base-consistent recorded positions**, not candidate-generated contact paths (avoid circular evidence). Compare:

```text
P:  x(t) ≈ x0 + a (q(t)-q0)  ; perpendicular RMS, line direction, axis stability
R:  x(t) ≈ o + R_a(q(t)-q0)(x0-o) ; radius/axial constancy, predicted arc, observed arc residual
```

For R, constant radius alone is weak when `R` is enormous: a straight line may have nearly constant radius over short travel. **Explicitly compare candidate-predicted sagitta/curvature to measured curvature and its uncertainty.** Only fail if the disagreement is statistically resolved; otherwise `ABSTAIN`. Keep contact-discrimination chi² if computed on independent held-out rows. For P, check line residual in physical units and normalized by actual positional uncertainty (not only a percent-of-travel heuristic). Do not use alleged `0.04 μm` residual as ground truth without verifying how the quantity was generated and its precision.

## 6. 3D force: supporting information only

Use the already-transformed, already-tared **object-side** `F_W(t) ∈ R³` and recorded TCP/EE velocity, on correctly aligned source rows. The force may be read from 3 columns of a recorded sensor array, but **never include torque components or reconstruct a full wrench** for joint selection.

On force-active samples compute:

```text
cos(F, v_EE)
cos(F, v_moving,P)
cos(F, v_moving,R)
angular separation(v_moving,P, v_moving,R)
paired per-block delta cosine / uncertainty / time-shift null
```

Reuse `force_guided_selection.force_guided_evidence()` and existing `force_vs_ee.csv` / `force_vs_candidate_motion.csv`. Avoid inventing a second force model. If the directional separation is below uncertainty, emit `FORCE_NONDISCRIMINATIVE`: that is **not** support for R. Sign and force power may indicate accelerating/braking or direction of interaction; negative `F·v` must **not** be an automatic `FAIL` for prismatic. Remove the hard veto in `selection_admissibility.force_power_evidence()` and change its integration to `SUPPORTS/OPPOSES/ABSTAIN`, with declared semantics.

Ensure lengths and timestamps match: the server patch passes `F=self.f_obj` over the full frame map but can pass sticking-only TCP coordinates while model `q/t` follow the training split. Define and validate a typed `JointSelectionTimeAlignment` containing model frame, original RGB-D/source frame, timestamp, contact mode, 3D force, TCP position and candidate state. Do not silently broadcast/misindex arrays. Record the matching sample count and skip inconsistent rows with explicit reasons.

## 7. A single deterministic final decision — NO R-FIRST FALLBACK

**Do not keep separate, competing decision rules** in `joint_type_choice()`, `r_failed_assess_p()`, v2, B1, B3, and offline paths. All must call the **same** final comparator using the same evidence record.

Recommended ranking (deterministic, auditable):

**Tier 1: candidate's independently supported physical contradictions.** If one candidate has a decisive, independent physical contradiction and the other does not, choose the noncontradicted one. A failed remote R never wins because pooled `rotation_detected=True`, held-out small residuals, or force direction. This is the storage case.

**Tier 2: independent positive kinematic/assembly evidence.** With no decisive contradictions, compare measured base-relative rotation, stable slide direction, credible hinge/interface, confirmed sticking path where applicable, and camera consensus. `ABSTAIN` is not counted as either PASS or FAIL.

**Tier 3: held-out RGB-D performance.** Use the same frozen fit/tracks/blocks; allow it to resolve otherwise physically plausible candidates only if the paired confidence/difference clears the existing separation criterion. If not, record `INDISTINGUISHABLE`.

**Tier 4: force direction as supporting evidence**, with noise and null controls. A tangential force is compatible with a hinge; therefore force alignment alone does not certify P. It must not resurrect an already contradicted R or veto a physically valid P during braking.

**Tier 5: required working-model fallback.** If both candidates have contradictions, compare (a) number/severity of independent contradictions, then (b) held-out evidence under identical masks, then (c) camera-consistent relative motion, then (d) explicit parsimony P on a true tie. Return a type **with LOW confidence and no physical-export certification**; report why both candidates failed. If insufficient data for a genuine motion decision, still emit the deterministic P working placeholder but do not invent q(t) or physics parameters.

Make a single `selection_trace.json` that explains exactly which tests the winner passed, failed or abstained, why alternatives lost, and whether the decision is physically identified or only a working approximation.

### Important fixed invariants

```python
assert decision.working_motion_model in ("revolute", "prismatic")
assert not (decision.physics_joint_export_ready and decision.working_model_is_approximation)
# If R has a decisive physical contradiction and P has none, working choice MUST be P.
# If P has a decisive physical contradiction and R has none, working choice MUST be R.
# Held-out R preference or pooled rotation can NEVER undo a decisive R physical contradiction.
# Both failed => choose best-effort P/R; export_ready=False; underlying failures retained.
```

## 8. Production integration: make v2 / B1 / B2 / B3 / offline identical

1. `run_selection_v2()` computes **and persists** a canonical evidence bundle (`candidate_assessments.json`, `per_camera_motion.json`, `contact_path_evidence.json`, `force_evidence.json` or versioned equivalent). Include the exact input hashes and resolved config/code hashes.
2. `force_guided_selection.reselect()` loads/reuses that same bundle unless an explicit new evidence bundle is passed. It must not silently default admissibility or camera balance to `None` when those data exist. Fail loudly on schema/hash mismatch or rebuild the cached *evidence-only* bundle. Preserve B0 as historical control if needed, but B1/B2/B3 use the new comparator.
3. In `force_guided_selection.run()`, calculate B3 with **the same evidence** plus the additional already-supported 3D force direction diagnostics. B3 must not make a new joint decision from old pooled-rotation heuristics. Record B0/B1/B2/B3 differences and their specific evidence contributions.
4. In `pipelines/joint_aware_reconstruction.py`, `st_select_v2()` must **consume the corrected B3** when enabled, and `st_authority()` must choose the corresponding **P or R candidate, q trajectory and axis**, not a previously cached R candidate. Add a runtime assertion checking selected type and authority type match.
5. In `multimodal_frontend.py`, ensure `_physical_inputs()` uses the proper mapped time basis, base-relative path when applicable, and per-segment sticking semantics; no force/pose validation if the required frame correspondence is missing.
6. In `offline_reselect.py`, use the **exact same** production function and evidence schema. Its report must show original pre-patch decision, repaired v2, repaired B3, and whether each stage changes the type; do not call offline “fixed” if production B3 still differs.
7. Cached B3 selections in `joint_selection_force_guided/vNNN` currently reuse outputs based only on input-file hashes. Include **source-code hash** (`physical_selection.py`, `selection_admissibility.py`, camera/contact/force modules, wrappers), **resolved selector-config hash**, and exact input hashes in the production cache key. Existing cache entries without those hashes are stale. Append new outputs; never overwrite old reports.
8. The `JointAuthority` and export/reconstruction stages must still receive the same existing fields/formats. No breaking schema changes without compatibility tests.

## 9. Offline validation protocol (before GPU work)

Discover **all ten** saved object runs in the server results tree (use the actual server paths, not a guessed experiment name). The critical case is the **storage drawer**; do not manually label it in the algorithm. Validate the known robot-dog/white-drawer/light-blue-box/fridge/laptop cases where cached data are available. If exactly ten distinct objects cannot be located, report which are missing rather than inventing outcomes.

**For every object**, using only existing `tracks_observations.npz`, candidate states, motion/assembly/contact/force evidence, fixed camera calibration and held-out partitions:

- Original decision (from saved JSON), patched v2, patched B3 and final `JointAuthority` type.
- Per-camera 3D translation, rotation, uncertainty/null, residuals, effective support; report dirty-camera rejection and leave-one-camera-out sensitivity.
- Both candidate assessments, hinge-interface distance/ratio and uncertainty, P axis and movement consistency, material-point path residuals (with segment mode), held-out P/R errors and separation, 3D-force alignment and any abstention.
- Working type, confidence, physical status, underlying diagnosis, failure codes, export readiness and the decision trace.
- Change/no-change relative to old decisions; **explain every changed object**, don't force the other nine to retain their labels if prior labels were wrong.
- Timings for offline re-selection. Reuse saved caches; no AllTracker, 3DGS retraining, dynamic fitting or PhysX.

Required outputs:

```text
<new_append_only_output_root>/
  RUN_METADATA.json
  per_object/<scene>/decision.json
  per_object/<scene>/candidate_assessments.json
  per_object/<scene>/per_camera_motion.json
  per_object/<scene>/selection_trace.json
  per_object/<scene>/replay_integration_check.json
  sweep_decisions.csv
  sweep_decisions.md
  coverage_summary.json
  failures_and_abstentions.json
```

**Mandatory storage success criterion** (supported by supplied diagnostics; verify source files before the claim):

```text
working_motion_model == "prismatic"
revolute: remote hinge contradicted (~23.95m vs ~0.64m half diagonal)
prismatic: translation-axis / RGB-D consistency explicitly evaluated
force-vs-EE: recorded as supporting or nondiscriminative, not the sole proof
v2 == B3 == final authority working type
no manually injected GT joint type
```

**Real revolute counterexample:** a genuine hinged fridge/door with camera-consistent rotation and plausible hinge geometry must remain revolute even if its force happens to be perfectly tangential to the motion. If the source cameras disagree or are missing, report reduced confidence rather than turning a sound hinge into P simply because of force alignment.

## 10. Mandatory tests (run before claiming completion)

Implement these in `tests/test_selection_admissibility.py`, `tests/test_joint_force_guided_selector.py`, plus a production-stage integration test file; use existing test fixtures and deterministic seeds.

### Decision & geometry

- [ ] D01: Remote R hinge with credible assembly evidence + coherent P => working `prismatic`, never R.
- [ ] D02: R hinge unobservable + remote / contradicted => evaluate P; no `HINGE_UNOBSERVABLE -> revolute` shortcut.
- [ ] D03: P rejected, R plausible with measured camera-consistent rotation => working `revolute`.
- [ ] D04: Both candidates independently fail => still a `prismatic|revolute` working choice, `LOW`, export not ready, all contradictions preserved; remove old test asserting `MODEL_INCONSISTENT/none`.
- [ ] D05: `SUPPORT_INCONSISTENT` with a good dominant rigid field => compare both; support conflict retained as diagnostic.
- [ ] D06: `NO_SIGNIFICANT_MOTION` => explicit lower-confidence working placeholder, not a fabricated measured motion.
- [ ] D07: Held-out R preference cannot select a physically rejected remote hinge.
- [ ] D08: R/P indistinguishable on held-out blocks => geometry and camera motion first, P only last tie break.
- [ ] D09: Genuine nearby hinge with real rotation stays R even if force aligns with point velocity.
- [ ] D10: Straight material-point path rejects a nearby R arc only if uncertainty resolves it; low-resolution path => ABSTAIN.
- [ ] D11: Huge-radius R radius constancy alone cannot be positive hinge evidence.
- [ ] D12: Prismatic with insufficient contact data never becomes `PASS` merely due to its type.
- [ ] D13: Sliding/unknown-slip path does not get a sticking-material-point curvature veto.
- [ ] D14: Multiple independent sticking segments are evaluated independently; no false single anchor.
- [ ] D15: Remote hinges with unavailable interface => ABSTAIN, not arbitrary 1x half-diagonal hard failure.

### Cameras / force / indexing

- [ ] D16: Six reliable translation cameras defeat two dirty rotation cameras despite the latter supplying 59% of pooled tracks.
- [ ] D17: Six real rotating cameras with consistent axes identify R despite unequal track counts.
- [ ] D18: Camera without rotation axis remains eligible to confirm observable translation.
- [ ] D19: Low-power camera abstains; no axis vote when its rotation amplitude is below its null.
- [ ] D20: Noisy/depth-edge track outliers are downweighted using evidence and not a hard `displacement > travel` rule.
- [ ] D21: Base-nudged object classification uses motion relative to base in both RGB-D and TCP geometry.
- [ ] D22: Signed 3D force may oppose velocity during braking without forcing P invalid.
- [ ] D23: Force agrees with both candidate tangents => `FORCE_NONDISCRIMINATIVE`, no forced R/P.
- [ ] D24: Force unavailable => visual/geometry choice still works and reports `UNAVAILABLE`.
- [ ] D25: Mismatched source-frame indices, heldout time maps, force rows or TCP poses fail explicitly; no broadcasts or fabricated alignment.
- [ ] D26: No torque/full-wrench/dynamics/PhysX functions appear in selector's dependencies.

### Production / cache / regressions

- [ ] D27: B1 and B3 both load the **new** admissibility and camera evidence; no default-`None` bypass.
- [ ] D28: End-to-end `st_select_v2 -> force_guided B3 -> st_authority` preserves selected P type/axis/q on storage fixture.
- [ ] D29: An old `v000` force-guided decision lacking code/config hash is NOT reused after patch.
- [ ] D30: Editing a selector file invalidates live B3 cache (not just offline cache); editing config or source data also invalidates it.
- [ ] D31: All 10 object re-selections run without AllTracker, 3DGS or PhysX and produce one R/P working type each.
- [ ] D32: Physical certification stays false for unidentifiable fallback despite the mandatory joint label.
- [ ] D33: No held-out/GT leakage into training of P/R candidates; paired prediction uses exactly the same observations.
- [ ] D34: Determinism: repeat the same cached evidence yields byte-identical type, reasons and candidate ranking (timestamps/provenance may be separated).
- [ ] D35: Offline and live selectors produce the **same** B3 result on identical input bundle and implementation hash.

In particular, **rewrite** the server test `test_inadmissible_prismatic_is_never_the_fallback()`: it currently *expects* `working_motion_model="none"` when both fail, which violates the user contract. The tests must not encode a known bug as desired behavior.

## 11. Implementation order and report

1. **Audit:** print `git status --short`, HEAD, diff paths, exact available run folders and cached evidence schema. Do not reset the worktree or discard Codex's existing patch.
2. **Repair comparator** in `physical_selection.py`: remove priority-by-branch and `joint_type_choice()` physical resurrection; guarantee R/P working output + separate confidence/status.
3. **Repair admissibility** in `selection_admissibility.py`: independent P/R tests, uncertainty-aware hinge/contact curvature, translation camera eligibility, force as supporting evidence.
4. **Repair camera/input alignment** with existing `motion_field`, `support_consistency`, `multimodal_frontend` data; no retraining.
5. **Wire production B3 and cache** and assert final authority type matches working type.
6. **Run targeted tests**, then existing joint-selection regression suite.
7. **Offline sweep on all ten objects**, append-only; explicitly analyze storage first and compare genuine R cases.
8. Write an implementation report with: modified files/diff summary, exact test commands/results, row-by-row 10-object decision table, storage trace, missing evidence, cache invalidation check, remaining failures and whether it is safe to resume full production. **Do not claim a fix from passing mock unit tests alone.**

### Completion conditions

This work is **NOT DONE** until the actual server's cached **storage** evidence yields `PRISMATIC` through **the final production B3 path**, its final authority has `joint_type="prismatic"`, and the complete 10-object report is saved. Do not alter source labels to make the test pass. If this condition fails, diagnose and correct the implementation on the cached evidence before touching heavy reconstruction jobs.

### Deliverables

- Corrected code in existing modules; no parallel duplicate selector.
- New or extended deterministic tests and all saved test logs.
- Append-only, provenance-keyed 10-object offline validation outputs.
- One Codex implementation report `JOINT_SELECTION_PHYSICAL_DECISION_IMPLEMENTATION_REPORT.md` with concrete evidence for storage and genuine revolute examples.
- No automatic commit/push unless explicitly authorized; do not interrupt running cluster jobs.
