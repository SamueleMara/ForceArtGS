# ForceArtGS — P0 implementation specification: definitive revolute `q(t)` branch consistency

**Target:** `SamueleMara/ForceArtGS`, branch `multimodal-tcp-contact` (audit baseline `3f93fecd3335b2feff32485c632445ec7ff9548f`, 2026-11-29).  
**Deliverable:** working code, tests, and an executed regression report. **Do not stop after adding an `np.unwrap()` helper.**  
**Scope:** revolute joint coordinate representation and its optimization, uncertainty, interpolation, EM iteration, frozen-joint full-video extension, and handoffs to dynamics. **Do not change joint-type selection rules, 3DGS training, the force model, or simulator physics as a side effect.**

## 0. Immediate task and hard success criterion

Fix the observed synthetic PARIS refrigerator and washer problem: a valid angular trajectory may contain an isolated integer-turn error, e.g.

```text
fridge: [ 1.298,  7.563,  1.262,  1.241,  1.225, 0.0, -0.5 ] rad
washer: [-0.618, -0.611, -6.886, -0.594, -0.588, 0.0,  0.04] rad
```

`7.563` and `7.563 - 2π` generate identical revolute poses. They **do not** generate identical finite-difference velocities or accelerations if taken as raw Euclidean coordinates. Likewise for `-6.886` versus `-6.886 + 2π`.

**Definition of done:** solver, regularizer, interpolation, returned `JointCandidate.q`, covariance, EM updates, exported `JointAuthority`, and full-video extension all use the **same physically consistent angular trajectory**. Injecting any integer `2π` offset into a valid individual revolute sample must not change observation loss, temporal-regularization cost, recovered physical motion, or downstream physical estimates (within declared numerical tolerances). Full synthetic fridge/washer tests must run on cached data and show the actual corrected trajectories and metrics.

A quick post-fit unwrap alone is **not sufficient**.

## 1. Audited code: understand before modifying

| File | Existing behavior / necessary change |
|---|---|
| `estimotion_2part/joint_discovery/geometry_fit.py` | `_Layout` stores a free scalar `q_t` per observed time; `fit_geometry()` computes covariance from the solver and then calls `interpolate_missing(q, observed_t | ref, timestamps)`. The proposed post-fit unwrap happens too late to fix the optimizer's temporal prior. |
| `estimotion_2part/joint_discovery/torch_lsq.py` | `_Problem.q_full()` scatters optimized observed `q` into *fixed seed values* for unobserved frames. `_Problem.prior_rows()` computes ordinary `torch.diff(q)` and angular acceleration. Those arbitrary fixed seed values participate in the objective but are **replaced after optimization**. Fix both the angular residual and missing-frame representation inside this class. |
| `estimotion_2part/joint_discovery/candidates.py` | `_graph_solve()` initializes joint coordinates; `interpolate_missing()` is ordinary linear interpolation. Keep it unchanged for prismatic; provide revolute-specific branch-aware interpolation at the appropriate boundary. |
| `estimotion_2part/joint_discovery/geometry_fit.py:fit_hypothesis()` | Four EM iterations by default; `q` is passed to anchor refinement and later geometry fits. Normalize it *before* the first E-step and after every M-step, preserving `q_ref=0`. |
| `estimotion_2part/joint_discovery/frozen_joint_extension.py` | Per-frame revolute states from `_solve()` are independently estimated; existing overlap validation uses ordinary `q_ext - q_parent`. Align modulo `2π` to the **frozen parent's continuous winding branch** before comparison and export. |
| `estimotion_2part/joint_discovery/selection_v2.py` | Writes `joint_candidates_v2.json`, `joint_states_v2.npz` and fitted joint state. Must receive corrected continuous angular trajectory and diagnostic provenance. |
| `estimotion_2part/joint_discovery/config.py` | `FitConfig.enable_temporal_prior=True`, `temporal_sigma_qacc=50.0` (rad/s² for R), `robust_loss='soft_l1'`, `robust_f_scale=3.0`. Preserve existing defaults except for explicitly added validated branch options. |

**Baseline details:** the current torch prior is essentially `v = diff(q)/diff(t); a = diff(v)/((t[2:]-t[:-2])/2); r = a/temporal_sigma_qacc`. It assumes the optimization variables are Euclidean despite the periodic revolute observations. The current covariance is derived from the robust Gauss–Newton/Schur blocks `res.A/B/D` **before** the post-fit interpolation. These two implementation facts must be addressed.

## 2. Mathematical contract: angular phase versus angular displacement

For revolute rotation, the configuration is an element of `SO(2)` about the fixed axis:

\[
 R(q)=R(q+2\pi k),\quad k\in\mathbb Z.
\]

Define the principal angular increment

\[
 \operatorname{wrap}(x)=\operatorname{atan2}(\sin x,\cos x)\in(-\pi,\pi].
\]

The **configuration** can be evaluated periodically; the **physical continuous joint trajectory** is its lift to the real line. The lift must satisfy the measured temporal continuity, reference gauge, and any independently grounded motion limits. A `2π`-shift of one sample must not create spurious acceleration penalty.

For successive timestamps `t[i] < t[i+1]`:

\[
 \Delta q_i=\operatorname{wrap}(q_{i+1}-q_i),\quad
 \dot q_{i+1/2}=\frac{\Delta q_i}{t_{i+1}-t_i},\quad
 a_i=\frac{2\big(\dot q_{i+1/2}-\dot q_{i-1/2}\big)}{t_{i+1}-t_{i-1}}.
\]

Use these for **revolute** temporal priors. Keep ordinary differences for **prismatic**. Do not transform revolute position residuals into Euclidean loss on raw `q`; the existing visual forward projection through `sin/cos` remains physically correct.

**Fundamental identifiability:** if actual angular motion between independently observed samples is `>= π` in magnitude, the number of hidden turns cannot generally be recovered from endpoint orientations alone. Do not silently make up those turns. Detect and report gaps where the winding is not supportable; where ground truth or sufficiently sampled intermediate motion resolves winding, genuine multi-turn motion (>2π total) must be preserved.

**Reference convention:** `q[reference_time_index] == 0` is the established **coordinate gauge**, not a claim that the object starts at its mechanical zero or that its initial velocity is zero. Keep the existing axis/anchor coordinate frame unchanged. Fixing `q_ref=0` is distinct from adding a global arbitrary `q` offset. It is valid to remove integer multiples of `2π` from the whole trajectory; arbitrary offsets require transforming anchors/other gauge data and are *not* permitted in this fix.

## 3. Required architecture: one shared revolute angle representation

Add a small, well-tested module, e.g. `estimotion_2part/joint_discovery/angle_branch.py`, with **pure functions** reusable from fitting, interpolation, post-processing and extension. Avoid copying subtly different `np.unwrap()` calls across modules.

Provide a clear API (names can differ when necessary, but document equivalence):

```python
wrap_pi(theta)                  # vectorized NumPy and torch-compatible or separate wrappers
circular_delta(q1, q0)         # wrap_pi(q1 - q0)
revolute_lift(q, observed, timestamps, ref, *, constraints=None)
revolute_interpolate(q_observed, observed, timestamps, ref, *, constraints=None)
branch_diagnostics(q_raw, q_lift, observed, timestamps, ref)
```

`revolute_lift` returns **both** the lifted trajectory and provenance/ambiguity diagnostics (integer winding adjustments per sample, max step, input-gap lengths, confidence/ambiguity flags). Nonfinite values are never silently coerced to zero. Preserve the reference gauge and source validity mask; `q_valid=False` remains false even if interpolation supplies a display/working value.

### 3.1 Sequence selection

- Sort all data by actual strictly increasing timestamps, not track IDs or camera observation row order.
- Build the continuous lift using shortest circular increments on **consecutive observed times** when continuity is justified. No unwrapping across an unsupported large gap without an explicit ambiguity note or stronger independently grounded motion constraint.
- Preserve legitimate windings accumulated over many small steps; do **not** clip `q` into `[-π, π]` globally.
- If the gap could hide extra revolutions, mark `AMBIGUOUS_WINDING` and retain a working reconstruction only if it can be represented honestly; do not certify its velocities/acceleration or pass it as validated dynamics GT.
- Do not use knowledge of which object is a fridge/washer, ground-truth joint values, or manually selected desired labels.
- No fixed arbitrary assumption of `q(t0)=0`; only the existing `q(ref)=0` representation is fixed.

### 3.2 Interpolating missing frames *inside the solver*

**Critical additional bug to fix:** `torch_lsq._Problem.q_full()` currently freezes unobserved timestamps at original seed values. Then `geometry_fit()` overwrites them after solving. As a result the temporal prior optimized can differ from the prior of the final exported trajectory, even for small angles.

Implement a **differentiable interpolation map** inside `_Problem.q_full()` for frames with no visual observation:

- Observed `q` values, including the fixed reference, are the only joint variables needed by the visual rows (preserve Schur structure).
- For a missing time `t` bracketed by observed samples `ta,tb`, interpolate along the shortest angular arc with the actual time fraction `α=(t-ta)/(tb-ta)`:

  `q_interp = qa + α * wrap_pi(qb - qa)` for revolute; ordinary linear for prismatic.

- Outside the observed span use the existing endpoint policy (hold nearest) **and explicitly report** those frames as extrapolated/unobserved. Do not fabricate rest-motion evidence.
- For revolute, evaluate the temporal prior using circular increments of this complete interpolated phase trajectory. During optimization the choice of branch of any observed sample must not affect either the vision loss or the interpolated phase or temporal loss.
- The map must be differentiable almost everywhere with PyTorch automatic differentiation. Treat increments near ±π as an **ambiguity boundary**, not as a smooth region. Apply documented guard/error/uncertainty handling, not a random branch choice.
- Implement the same interpolation rule for NumPy output, and assert that the exported continuous lift's `q(t)` and the optimizer's SO(2) trajectory match modulo `2π` at **every** timestamp. Ensure their temporal prior costs also agree.
- `torch_lsq.linearize()` currently assumes **each vision observation depends only on the free `q` of its own timestamp**. This remains true if only missing frames are interpolated; do not inadvertently interpolate observed frames or break the existing sparse Schur Jacobian. `prior_rows` already uses `torch.func.jacfwd`; ensure it differentiates through the interpolated missing states. Check `extra_rows`/Stage-E contact dependencies for out-of-observation timestamps (finite-difference Jacobian must cover all actual dependencies).
- If there are no observed variable times beyond the fixed reference, handle as insufficient data instead of reporting an identified trajectory.

This change must be tested separately with regular irregular timestamps and observation gaps. If a smaller implementation of the same mathematical invariant is possible, show it to Codex's report and test **objective invariance and optimizer/output parity**; do not simply declare the issue solved.

## 4. Required changes in the fitting algorithm

### 4.1 `torch_lsq.py`: branch-invariant temporal regularizer

Update `_Problem.prior_rows()` to use `wrap_pi(diff(q))` **only** when `kind == 'revolute'`. Integrate it with the branch-aware in-solver missing-frame interpolation above.

- In PyTorch, implement differentiable `atan2(sin(delta), cos(delta))` without `.detach()`, NumPy round in the graph, or nondifferentiable angle clipping. A projection/branch change may be done between solver iterations, but never silently through a detached operation in a residual.
- Preserve the original real-valued acceleration normalization on irregular timestamps and current `temporal_sigma_qacc`. Keep `soft_l1`/IRLS and exact forward-mode Jacobians.
- The objective and its analytic/autodiff Jacobian must be **invariant under `q_k += 2πn` at any observed revolute frame**, excluding intentionally flagged ambiguous ±π boundaries.
- Assert parity of the robust objective evaluated from the solver's final state, from a `2π`-shifted state, and from the exported lifted trajectory.
- Do not change the prismatic prior or the pose functions in `rigid_kinematics.py`.

### 4.2 `geometry_fit.py`: normalize both entrance and exit of fitting

- Normalize **revolute seeds before the first anchor inversion and first EM E-step**. The seed can come from `_graph_solve` and may have missing frames; use the shared lift/interpolation policy. Ensure finite solver initialization.
- Before each M-step, canonicalize/align the candidate revolute trajectory to its previous continuous lift and to `q_ref=0`; never create a new winding discontinuity between iterations.
- After `torch_lsq.solve`, reconstruct the continuous revolute lift **on observed frames**, interpolate consistently for missing ones, and check pose invariance on *all* frames.
- If the final physical objective, solver cost, or regularizer changes materially between original and normalized representations, **do not accept the postprocessed q**. Re-run the fitting/linearization using the normalized initialization and correct objective until convergence within the configured solver budget; otherwise return explicit `BRANCH_OBJECTIVE_MISMATCH` or `BRANCH_REFINEMENT_FAILED` diagnostics.
- Do not just run `np.unwrap` after the covariance computation and leave `res.cost`/`res.A,B,D` describing a different objective.
- Compute the final Schur/Gauss–Newton covariance, diagnostics and exported `q_uncertainty` from the **accepted** branch-consistent solution. Since a pure integer `2π` shift is locally an exact gauge symmetry away from wrap boundaries, a recomputation may give equal covariance; check numerically rather than assuming.
- Keep `q_valid` equal to actual visually constrained timestamps; the interpolated missing frames are **not measurements**. If a covariance for missing frames is supplied, mark it as propagated/interpolated uncertainty, never as directly observed.
- Keep current `max_nfev`/EM budget and report if re-solve consumes extra evaluations; do not hide significant new runtime behind a silent loop.

### 4.3 Stage E / additional contact residuals

- Inspect every `extra.residuals(kind, axis, origin, q)` consumer. Position-based revolute contact constraints should be periodic; velocity-based constraints may require circular `Δq/Δt`, not raw differences.
- Confirm extra residuals are invariant to a per-frame `2π` shift where physically appropriate; if not, fix their angular derivative implementation or explicitly document a physical assumption that makes them nonperiodic.
- Preserve existing recorded contact/slip semantics. Do not invent new contact detection, retare measured force or change the 3D-force-only joint-selection rules.

## 5. Frozen-joint extension and downstream consumers (not optional)

### 5.1 `frozen_joint_extension.py`

It currently estimates each `q_ext[t]` independently and compares `q_ext - q_parent` directly on overlapping frames. This can fail for identical poses represented on different `2π` branches.

- Align each revolute `q_ext[t]` to the continuous winding branch of the **frozen parent trajectory** using exact frame/source indices and timestamps; choose integer branches respecting temporal continuity and the parent overlap values.
- On overlap, compare **physical pose** (`wrap_pi(q_ext - q_parent)`) as a separate metric from the unwrapped coordinate difference. Both must be reported. Do not let a `2π` gauge jump create `INCONSISTENT_WITH_AUTHORITY`.
- Keep the existing frozen axis, hinge, anchor convention, `q_ref` gauge, base-frame option, original parent authority ID, and original parent samples; never refit geometry to hide a branch mismatch.
- If a long missing segment makes winding ambiguous, expose it as a status/flag and withhold the trajectory from validated velocity/dynamics calculations; preserve any usable working render model.
- Check the base-frame correction and interpolation order: apply consistent angular lifting on the **relative-to-base** joint coordinate, not on the raw world rotation that also contains base motion.

### 5.2 Export / authority / PhysX contract

- Trace `joint_states*.npz`, `joint_candidates*.json`, `JointAuthority`, `q(t)` extension, rest-to-rest extraction, dynamics estimation, simulation handoff, and cross-demo readers. Ensure they use one continuous angular coordinate; do not leave a second consumer differentiating wrapped angles.
- Add a compact `revolute_branch` provenance block: algorithm version, corrected sample count, integer turn offsets, max physically inferred step, ambiguous gaps, reference gauge, solver-cost parity, temporal-prior parity, and resulting authority SHA/version.
- On historical saved data, do **not** modify originals in place. Create a versioned branch-corrected authority/selection artifact; invalidate downstream derived cache keys that depend on the old trajectory. Do not silently reuse previously fitted `M,c` or cross-demo metrics from corrupted `q(t)`.
- The physical joint type remains whatever the independent joint-type selector decided. **Never change revolute/prismatic type based solely on a branch spike.**

## 6. Numerical invariants (must be machine checked)

1. **SO(2) invariance:** `A_revolute(q)` and `A_revolute(q + 2πk)` agree to approximately floating-point tolerance for arbitrary integer `k`; same for transformed material points.
2. **Temporal invariance:** at every well-resolved adjacent pair, `wrap(q[i+1]-q[i])` is invariant to arbitrary independent integer turns in either sample.
3. **Objective invariance:** the entire robust least-squares objective (visual + temporal + applicable contact rows) is unchanged by independent integer `2π` shifts at observed frames, within a documented floating-point tolerance.
4. **Gauge:** exported `q_ref == 0` to numerical precision (without redefining physical initial position).
5. **Lift consistency:** output `q_lift` matches solver's SO(2) prediction at each timestamp; output `q_lift` has no artificial one-frame `2π` spikes.
6. **Interpolation parity:** for unobserved frames, the same circular interpolation produces solver and exported poses; missing-time values do not remain frozen stale seeds in the optimizer.
7. **Jacobian parity:** compare `torch.func` Jacobian blocks of the revised temporal rows with central finite differences (away from ±π). Include missing-frame dependencies, nonuniform timestamps, CPU and available CUDA.
8. **Covariance consistency:** final reported Jacobian/Hessian blocks, cost, uncertainty and accepted output all refer to the **same** final solution and residual definition.
9. **Physical derivatives:** `qdot`, `qddot` computed on a high-confidence continuous lift contain no impulse caused exclusively by integer-turn representation.
10. **Real high-speed motion:** a genuine >2π rotation accumulated over sufficiently sampled small steps must be preserved; gaps with ambiguous winding explicitly reported, never silently forced to 0 turns.

Do **not** treat a low robust visual reprojection loss alone as a pass; visual reprojection is inherently blind to integer winding numbers.

## 7. Mandatory tests (run, don't merely write)

Implement the tests in a dedicated `tests/test_revolute_branch_consistency.py` and appropriate existing regression suites. At least the following cases must pass:

**Pure angular representation (T01–T08)**

- T01 fridge spike `1.298, 7.563, 1.262` repaired without altering any revolute poses.
- T02 washer negative spike `-6.886` repaired identically.
- T03 reference timestamp in the middle; `q_ref=0` and true angle before/after reference preserved.
- T04 multiple isolated positive and negative integer-turn errors, including consecutive corrupted frames.
- T05 random independent integer `2π` offsets at **every other** sample; recovered continuous lift and pose invariance.
- T06 genuine continuous angular sweep >2π; no truncation to principal branch.
- T07 NaNs, nonmonotone/duplicate times (must fail clearly), missing first/last measurements, masked support.
- T08 indistinguishable hidden turns over a long gap; record `AMBIGUOUS_WINDING` and do not invent a unique true trajectory.

**Optimizer/regularizer (T09–T18)**

- T09 objective and all individual temporal residuals invariant to integer `2π` shifts at any observed frame.
- T10 current fridge/washer spike reproduces a huge temporal acceleration **before** the fix and none afterwards with same camera pose.
- T11 irregular timestamps: exact acceleration normalization and finite-difference/autodiff Jacobians.
- T12 missing-frame interpolation inside `_Problem.q_full()` responds to optimized neighboring observed `q` (was fixed in old code).
- T13 full robust solver objective equals recomputed final objective after export; compare original, shifted, canonical states.
- T14 full `fit_geometry()` synthetic test with one injected branch error in its initializer; same geometry and final cost as clean seed.
- T15 complete `fit_hypothesis()`/EM seed/iteration regression; no recurring spikes after later iterations.
- T16 marginal covariance computed from final accepted solution; finite/valid uncertainty, same within tolerance under integer `2π` shifts.
- T17 preexisting prismatic solutions bitwise identical where feasible; no prismatic behavior change.
- T18 Stage E additional contact residuals preserve angular pose invariance; no wrong derivative from wrapped `q`.

**Authority, downstream, synthetic real runs (T19–T28)**

- T19 frozen-joint extension: independently estimated `q_ext` with different integer branches on overlap still matches frozen parent physically and numerically after alignment.
- T20 extension with base motion preserves relative-to-base angular trajectory and frozen axis/hinge.
- T21 long-gap extension reports winding ambiguity rather than inventing rotations.
- T22 `JointAuthority` and serialized `q(t)`/`q_sigma`/`q_valid` stable under round-trip with metadata and versioned provenance.
- T23 downstream finite-difference velocity/acceleration from repaired state matches synthetic GT within measured noise; no `2π/dt` spikes.
- T24 dynamics/rest-to-rest output no longer gets huge artificial angular travel/acceleration from a single branch error.
- T25 **actual cached synthetic PARIS refrigerator**: run detection/fitting/export over stored episode, compare before/after `q`, max jump, temporal prior, RGB-D loss, hinge, `q`/velocity errors, and downstream PhysX results where available.
- T26 **actual cached synthetic PARIS washer**: same outputs as T25.
- T27 at least one physically genuine revolute real/synthetic object with a substantial valid turn: retain correct shape, axis, hinge, and joint type.
- T28 at least one known prismatic object, plus a no-motion/short-motion episode: no regressions or fabricated angular windings.

**Additional system gates (T29–T34)**

- T29 CPU vs available CUDA solver consistency (test tolerance and deterministic seed recorded).
- T30 cache invalidation when branch algorithm/config/code or source q changes; old output retained.
- T31 end-to-end rerun from cached observations to final authority (not mocked), and confirm every downstream consumer reads the newly versioned authority.
- T32 jointly evaluate many missing-frame gaps and false `2π` branches under a varying acceleration true trajectory; solver/export objectives agree.
- T33 verify boundary behavior near ±π does not produce NaNs/undefined Jacobians: explicit branch ambiguity, not silent wrong winding.
- T34 all existing articulation and cross-demo tests affected by joint states must pass; report exact commands, skips and failures.

**Do not hardcode expected fridge/washer q arrays in the algorithm**; they may only appear as test fixtures.

## 8. Required execution on the server

Run in the existing `forceartgs` environment; do not install competing packages or use another unrelated conda environment. Identify the **actual** cached PARIS synthetic fridge/washer run locations by search; never invent their paths.

Execution sequence:

1. `git status --short`, record exact commit and dirty diff; avoid overwriting unrelated work.
2. Reproduce the two reported pathologies on existing pre-patch artifacts. Save a baseline report with original timestamps, q and q-valid masks, adjacent angular differences, temporal-prior values, pose residuals, and fit/extension status.
3. Implement `angle_branch.py`, the torch prior and differentiable interpolation, the full `geometry_fit()` integration, Stage E checks, and frozen extension alignment.
4. Run unit tests including Jacobian, invariance, genuine full-turn, and missing-data edge cases.
5. Re-run **the real cached** fridge/washer synthetic episodes from the earliest stage required to recompute the optimized q. Merely applying the helper to previously saved `q` **does not count**. Reuse cached track observations and cameras; do not re-run 3DGS or AllTracker unless essential source data is missing.
6. Re-run the joint-state export and full-video extension, then the relevant cached dynamics/PhysX replay if already configured. Compare both positions and derivatives, and report unchanged pose quality and any changed dynamics result.
7. Run a small non-fridge regression set: prismatic, genuine revolute, one missing-data example. Do **not** launch the full SLURM sweep until these are green.
8. Produce the report and an explicit success/failure conclusion; update tests and docs. Commit only after all hard acceptance gates pass, otherwise leave a transparent status without claiming it is fixed.

## 9. Required outputs

Create a dated/commit-tagged `reports/revolute_branch_fix/` (or equivalent established reporting destination) containing:

- `README.md`: actual commit, files touched, behavior changed, root-cause explanation, exact test commands, limitations.
- `baseline_vs_fixed.csv`: scene, episode, input frame, timestamp, q_raw, q_corrected, integer branch k, q_valid, q_sigma, gap flag, per-frame qdot/qddot, solver objective components.
- `fit_summary.csv`: per episode seed, pre/post LS cost and temporal cost, reprojection/RGB-D residuals, max `|Δq|`, hinge/axis change, covariance status, solver restarts, ambiguity flags.
- `downstream_summary.csv`: per episode original/new authority ID, q(t) errors vs synthetic GT, qdot errors, dynamics estimates and PhysX replay metrics if available; state `NOT_RUN` when unavailable.
- `fridge_q_comparison.png` and `washer_q_comparison.png`: raw vs fixed q and (separately) derivatives, with visually constrained versus interpolated frames distinguished.
- `tests.txt`: full `pytest` summary, no selective omission of failed tests, and external dependencies skipped.
- `branch_contract.json`: schema version and exact implementation/config/source hashes used for downstream cache invalidation.

Never report merely that the helper's three new tests passed. Show that the **real optimizer** and **real authority consumer** are fixed.

## 10. Explicit prohibited shortcuts

- **Not acceptable:** only `q = np.unwrap(q)` after `torch_lsq.solve`.
- **Not acceptable:** suppressing downstream velocity spikes by clipping, smoothing or deleting frames while preserving a corrupt optimizer prior.
- **Not acceptable:** changing `temporal_sigma_qacc` or turning the prior off to conceal the issue.
- **Not acceptable:** imposing a guessed total-angle range `[-π,π]`, or forbidding real multi-turn hinges.
- **Not acceptable:** replacing the user's physically calibrated RGB-D tracks or force data with GT labels.
- **Not acceptable:** silently treating interpolation over missing observations as measured q.
- **Not acceptable:** writing dynamics files from old cached invalid angular trajectories after the branch algorithm has changed.
- **Not acceptable:** asserting the entire historical 3DGS/PhysX pipeline is fixed because a purely mathematical unit test passes.

## 11. Completion report format

Codex must finish with this exact checklist, filled with evidence:

```text
[ ] Branch-invariant revolute temporal prior implemented INSIDE torch_lsq
[ ] Missing-frame interpolation consistent INSIDE optimizer
[ ] Seed normalization and each EM iteration protected
[ ] Final solver objective, Jacobian/covariance and exported q agree
[ ] Frozen full-video extension aligned to parent winding branch
[ ] Prismatic unchanged and genuine multi-turn revolute preserved
[ ] Real cached PARIS fridge test executed, artifacts and metrics linked
[ ] Real cached PARIS washer test executed, artifacts and metrics linked
[ ] Downstream PhysX/dynamics q and derivative consumers checked
[ ] All regression tests run; exact failures and skips reported
[ ] Source/implementation/config hashes invalidate stale q-dependent caches

Remaining risks:
- ...
```

**Do the implementation now. Do not answer with another plan, a suggested arbitrary threshold, or a request for permission. If full synthetic cached inputs are absent, implement and test the code with deterministic synthetic fixtures, report that the real-data acceptance criterion remains `BLOCKED`, and give the exact missing file(s)—do not fabricate a success.**
