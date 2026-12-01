Verification
============

sft-wick's correctness rests on two layers of evidence:

1. A **deductive** test suite (Phases 1–8 plus the later feature
   suites; every file, its reference and its collected test count are
   listed in the generated :doc:`catalog`) that pits each elementary
   transformation in the package against an independent reference.
   A failure points at a specific module.
2. Eight end-to-end demos.  Three are **inductive** (Gaussian driving,
   and two independent kinds of non-Gaussian driving): they compare the
   package's full pipeline to direct simulation of the same stochastic
   equation over a large parameter grid.  Demos 4 to 8 compare it to an
   exact reference instead, the moment hierarchy of the same process,
   which shares no code with the package.

The two layers cover different things.  The deductive suite checks the
machinery *per step*; the demos check the output against physics on
non-trivial problems.

.. toctree::
   :maxdepth: 1

   reference_checks
   benchmarks
   coverage_audits
   release_comparisons

What the deductive suite checks
-------------------------------

Most scientific software is validated **inductively**: run it on a
case where the expected answer is known (comparison to simulation, a
known limit, published numbers) and check that they agree.  That shows
only that the answer is right *in the tested regime*.  A bug can still
hide in any untested regime.

Deductive verification checks each elementary transformation the code
performs (expanding products, applying Wick's theorem, collapsing
component-index sums, integrating a diagram numerically) against an
**independent** reference, *exactly* or within a tolerance set by the
numerical method.  Each pass supports the transformation on the inputs
covered by that check. A failing test helps locate a regression in a
specific step.

The suite has eight phases.  Phases 1–4 cover the symbolic + numerical
core; Phases 5–8 were added alongside the L1/L2 wrapper layer to cover
spatial homogeneity, white-noise components, dynamic non-local
couplings, time-dependent linear operators, and the end-to-end
workflow and YAML-config layers.

Phase 1: Symbolic expansion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*File: ``tests/test_deductive_expansion.py``, ~80 tests, <1 s.*

The operator-level Wick engine, simplification passes,
diagram-canonicalisation, and index-routing logic are compared
against a brute-force reference (``tests/brute_wick.py``) that has
**zero imports from sft-wick** and therefore constitutes an
independent re-implementation of the same rules.

For the simplest non-trivial case (order 2, scalar / two-component
field, single cubic vertex) the brute reference enumerates all 105
candidate pairings and classifies each by vanishing reason:

=====================================  ======
ψ-ψ contractions (auto-zero)            15
R(x,x) killed by Itô                    48
Causal R-loops (cycle check)            12
Surviving pairings                      30
Labelled spatial topologies              12
Canonical Feynman diagrams (after       6
vertex-relabeling)
=====================================  ======

Every one of those integers has a dedicated test that cross-checks
it against sft-wick's output.  Topics covered:

- pairing count ``(2n−1)!!`` for n=2..5 (T1)
- per-pairing vanishing rules (T2)
- operator-level Wick sum vs brute propagator-product sum (T3)
- operator pairings of each spatial topology, from its routings (T4)
- the two ``compute_moment`` paths (collect_topology=False vs True)
  produce the same Feynman topology set (T5).  They share ``r_classes``
  and ``r_vanishes``, so this checks the code after those two; the hand
  counts in T2 and T3 check those two.
- rational prefactor :math:`(-1)^n / n! \times \mathrm{multinomial}` (T6)
- response-phase :math:`(-i)^{n_R}` (T7)
- three canonical-form algorithms (the typed key of
  ``compute_moment_numerical`` with the built-in canonicaliser and with
  pynauty, and the brute permutation search) induce the same equivalence
  relation on Case A, whose two vertices are one local vertex (T8).  With
  two vertex types of one shape the typed key separates classes that the
  brute search merges.  ``tests/test_typed_canonical_key.py`` checks the typed
  key on several vertex types against a relabelling reference with no
  sft-wick imports (``tests/brute_relabel.py``).
- diagram-collection soundness: no false merges, no false splits (T9)
- individual simplification passes (T10)
- non-local vertex instantiation and leg-count vanishing (T11, T12)
- FK coupling-sum collapse at N=2 and N=3 (T13, T20)
- α=0 regression between Case A and Case B (T14)
- multi-component coverage at N∈{1,2,3} with hand-derived closed
  forms for all six order-2 FF diagrams (T15–T19)
- non-iso propagator consistency (T21)
- ``apply_diagonal`` retains ``KroneckerDelta(a, b)`` for external
  observable indices so cross-pair (a != b) order-0 evaluates to 0
  under ``diag_C=True`` (regression lock for a long-standing bug
  that demo1 / FF tests didn't catch because they only exercise
  diagonal observable pairs).

Phase 2: Propagator numerics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*File: ``tests/test_deductive_numerics.py``, 46 tests.*

The closed-form :math:`C(t, t')` formula and the package's
``PropagatorCache`` are verified against domain-split
``scipy.dblquad`` references that reach 1e-12 relative precision.

- closed-form C vs adaptive-quadrature (domain-split to kill the
  cusp at :math:`\tau_1=\tau_2`, N1)
- Gauss-Legendre and trapezoidal quadrature convergence (N2)
- stationarity limit :math:`C \to \lambda / [\gamma(\gamma+1/\sigma_t)]` (N3)
- dimensional scaling in :math:`\lambda` and :math:`\gamma` (N4)
- α=0 regression for the two-kernel form (N5)
- two-kernel :math:`\kappa^{(2)}_{\mathrm{eff}}` shape at α>0 (N6)
- spline-table (``precompute_C_table``) interpolation error (N7)
- Itô rule end-to-end (N8)
- off-diagonal :math:`\kappa^{(2)}` → non-diagonal C propagator (N9)

Phase 3: Full diagram evaluation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*~3 tests, ~1 s.*

For the double-tadpole diagram (where the time integral factorises
into two independent 1-D integrals, each evaluable to machine
precision via ``scipy.quad``), QMC and ``scipy.nquad`` are compared
to the closed-form reference to 1e-6 relative (P1).  The QMC path
is also compared to the closed-form moment :math:`B^2` (a product of
two order-1 tadpoles, with no factor :math:`N^2`) within its
self-reported 3σ error band (P2), and the Sobol convergence rate is
checked across a scan of ``n_samples`` (P3).

Phase 4: Alternative-path consistency
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*~7 tests, ~17 s.*

sft-wick exposes multiple paths for the same computation (a symbolic
engine that groups topologies by a canonical key, a vectorised QMC, a
parallel batch).  Each alternative is compared against a tested baseline.

=====================================  ================================
Alternative                            Baseline
=====================================  ================================
``compute_moment_numerical``           ``compute_moment`` (C1)
parallel ``n_jobs=-1``                 serial ``n_jobs=1`` (C2, C5)
``integrate_moment_qmc_vectorized``    ``integrate_moment_qmc`` (C3)
``integrate_two_point_qmc``            ``scipy.nquad`` reference (C4)
dispatcher auto-selection              explicit method paths (C6)
=====================================  ================================

The default ``integrate_moment(method='qmc')`` auto-selects the
vectorised path whenever the cache supports batch C evaluation: a
**208× speedup** over the previous scalar default, with bit-identical
results.

Phase 5: Spatial coordinates (homogeneity modes)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*File: ``tests/test_deductive_numerics.py``, ``TestSpatialAwareCache``
(S1–S8 + S2b/S6b) and ``tests/test_d_dim_spatial.py`` (DD1, DD2).*

The spatial caches add three homogeneity-dependent code paths:
translation (1-D or d-dim, reduces to ``r = ||x1 - x2||``),
rotation (radial + Legendre, accepts d-dim unit vectors), and
general (full 2-D, scalar-x only on the full-grid path).  Each
has its own ``precompute_C_table_*`` builder and its own spline
backend.  Phase 5 verifies that:

- translation and general give bit-identical answers on
  translation-invariant inputs (S3);
- rotation reduces to closed-form on the direct-radial kernel (S6);
- bubble-diagram cross-group C scaling
  :math:`\xi(r)/\xi(0) = e^{-r/\sigma_x}^{n_{\mathrm{cross}}}` holds
  under both eager and lazy cache builds (S5, S7);
- translation accepts d=3 vector positions and reduces them to the
  right scalar ``r`` (S2b);
- rotation accepts d=3 unit-vector inputs (S6b);
- general full-grid mode raises ``NotImplementedError`` on vector
  inputs and directs the user to lazy mode (S8);
- ``Expansion.evaluate(positions=...)`` end-to-end produces the
  same total for 1-D scalar and equivalent 3-D vector
  configurations (DD1), and is rotation-isotropic for
  translation-invariant noise (DD2).

``tests/test_offdiagonal_c_tables.py`` adds the case where C is not
component-diagonal: a dense R, a component-mixing :math:`\kappa^2`, a
matrix :math:`\sigma^2`.  Every table then holds all :math:`N^2` entries
:math:`C_{ab}`, filled from its ``t2 >= t1`` half through
:math:`C_{ab}(t_1, t_2) = C_{ba}(t_2, t_1)` where the kernel admits it and
cell by cell where it does not.  The tables are checked against the
Lyapunov equation of the Markov embedding of the same noise, which shares
no code with the package, at :math:`a \neq b`, at :math:`r \neq 0` and at
both orders of the two times, together with every C lookup: the scalar
loop, the batched QMC and Gauss-Legendre products, ``integrate_over``,
``external_times``, ``integrate_two_point_qmc``, and the legacy time-only
table.

Phase 6: White-noise component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*``TestWhiteNoiseComponent``, W1–W3.*

``GaussianNoise.sigma2`` adds a δ(t-t')·σ²(t) white-noise term to
κ².  Phase 6 verifies linearity (W2: smooth + white = sum of both
evaluated separately) and that the white-noise piece is absorbed into
the lazy translation spline alongside the smooth kernel (W3).

Phase 7: Dynamic non-local coupling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*``tests/test_workflow_config.py``, ``tests/test_dynamic_coupling.py``,
and demo2 validation.*

Non-local vertices with callable coupling tensors are routed
through :class:`~sft_wick.evaluate.DynamicCouplingPromise` by
``integrate_moment_qmc_vectorized``, ``integrate_moment_gauss_legendre``,
``integrate_moment_qmc`` and the zero-dimensional path (no time
variable left to integrate). Two contracts are supported:

* ``fn(n_list, t_list) → tensor``: per-sample call (default).
* ``fn(n_2d, t_2d) → (n_samples, ...)`` when the user opts in via
  ``NonLocalVertex(coupling_vectorized=True)``: one call per
  integrand and leg order, useful for heavy callables;
  ``integrate_moment_qmc`` calls it once per sample and leg order
  instead, as a batch of one (``n_samples = 1``).

Locked invariants:

* **DC1**: a constant callable κ^(3) and the same constant tensor
  agree on every order-4 FK diagram, including the propagator-indexed
  ones (rel 1e-12).
* **WF6**: a constant callable κ^(3) routed through the dynamic
  path produces the same FK total as the same constant tensor on
  the static fast path (rtol 1e-10).
* **WF7**: per-sample and vectorised callables produce
  bit-identical totals (rtol 1e-10).
* **LO0-LO6** (``tests/test_nonlocal_leg_order.py``): a callable κ
  is evaluated at each coupling-sum term's own leg order: every
  integration route and the order-2 FK channel match a numpy hand
  contraction to 1e-12, for kernels with and without point symmetry.
* Validated against demo2's FK channel to 0.48 % relative agreement
  against the hand-coded reference integrator.

Phase 8: Time-dependent linear operator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*``tests/test_diagonal_A_time_dependent.py``, T1–T4.*

``DiagonalA(gamma=callable)`` accepts a time-dependent γ(t) and
pre-computes :math:`\Gamma_a(t) = \int_{t_c}^t \gamma_a(\tau) d\tau` on a
grid as a cubic spline, from :math:`t_c` = ``t_min_cache`` (which
:class:`~sft_wick.workflow.system.System` extends down to its ``t_min``) to
``t_max_cache``.  Phase 8 checks:

- callable-constant γ matches the static list input (T1, T1b);
- linear γ(t) = g₀ + g₁·t agrees with its closed-form Γ(t) (T2);
- causality R(t₁, t₂)=0 for t₁<t₂ is preserved (T3);
- end-to-end :class:`~sft_wick.workflow.system.System` round-trip works
  with the time-dependent path (T4).

Phases WF + CF: Workflow and YAML round-trip
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*``tests/test_workflow.py`` (WF1–WF5) and
``tests/test_workflow_config.py`` (CF1–CF5).*

WF tests check that :class:`~sft_wick.workflow.Expansion.sweep`
reproduces validate_phase5.py reference values to 1e-5 relative
(WF4), that :meth:`by_vertex_type` classifies demo2's 6 FF + 2 FK
order-2 diagrams correctly (WF3), and that
:class:`~sft_wick.workflow.SweepResult.totals` has the expected
DataFrame schema (WF5).

CF tests verify that a YAML config → Python :class:`System`
round-trip produces a structurally identical system (CF1, CF2), and
that the full YAML-driven ``run_workflow`` agrees with the equivalent
L1 Python pipeline to rtol=1e-10 (CF3, a bit-identity equivalence
check).  CF4 exercises ``--override``, CF5 covers malformed-input
errors.

What the deductive suite buys you
---------------------------------

The deductive tests (per-file counts in :doc:`catalog`) do **not**
prove that every physical observable is computed correctly in every
regime; no test suite can make that claim.  They do establish:

- Every known failure mode at the tested scale has a specific test
  catching it, so a future bug cannot silently pass through.
- Any future regression in a specific transformation produces a
  specific failing test that points at the broken module.
- The multiple alternative paths (fast, parallel, numerical) all
  return the same answer as the default, and the dispatcher picks
  the fastest compatible path automatically.
- Symbolic and numerical layers are decoupled: Phase 1 does not
  depend on Phase 2 passing and vice versa, so a numerical bug
  cannot mask a symbolic bug or vice versa.

.. _verification-demos:

End-to-end validation: the demos
---------------------------------

For full **inductive** validation against direct simulation on
physically non-trivial problems, see demos 1-3 in ``examples/``;
demos 4 to 8 are checked against an exact reference instead:

**examples/demo1**: Gaussian driving
  Two-component Langevin system with quadratic self-interactions,
  Gaussian :math:`\eta` with exponential space-time covariance,
  compared against a Heun-integrated Monte Carlo simulation with
  :math:`10^5` realisations.  Perturbative expansion to order 4
  (0th, 2nd, 4th FF).  Agreement within the MC error envelope
  across the full :math:`(r, t)` grid.  Open:
  ``examples/demo1/analysis.ipynb``.

**examples/demo2**: Non-Gaussian driving, non-local MSR vertex
  Same Langevin system with a quadratic deformation of the noise
  :math:`\tilde\eta = \eta + \alpha(\eta^2 - \lambda)`.  The
  resulting :math:`\kappa^{(3)}` introduces a non-local ψψψ
  interaction vertex, splitting the order-2 diagrams into
  **FF** (6) + **FK** (2) + **KK** (0, selection-rule forbidden).
  Demonstrates:

  - the non-local vertex infrastructure
    (:class:`~sft_wick.vertices.Vertex` with ``local=False``)
  - a coupling-mediated **selection rule** forcing FK to contribute
    only to the cross correlator :math:`\xi_{12}`
  - the first-principle two-kernel
    :math:`\kappa^{(2)}_{\mathrm{eff}} = \lambda \kappa_k +
    2\alpha^2\lambda^2 \kappa_k^2` closing the diagonal residual at
    the expected 1:1 level.

  Open: ``examples/demo2/analysis.ipynb``.

**examples/demo3**: filtered Poisson (shot) noise
  A second, independent kind of non-Gaussian driving: the noise is a
  filtered Poisson (shot) process.  Events :math:`(x_k, s_k)` are drawn
  from a Poisson process of rate :math:`\nu`, each contributing a
  pulse :math:`h\,w(x - x_k)\,g(t - s_k)`, with the mean subtracted.
  Campbell's theorem gives *every* cumulant in closed form, and all
  of them factor through the single source point, so the
  R-contracted non-local vertex
  (``NonLocalVertex(already_R_contracted=True)``) is **exact** here
  at any leg count :math:`m`.  Two levels:

  - At **Level A** (:math:`F = 0`) the m-point function is a *single*
    diagram equal to a closed form, which the package reproduces to
    1.4e-16 (3-point) and 6.6e-16 (connected 4-point) relative.
    Its reference simulation is **event-exact** (no time stepping, no
    spatial discretisation), so the only error is Monte
    Carlo: over :math:`1.2\times10^6` realisations every pull on
    :math:`\langle\phi^3\rangle(t)` is ≤ 0.64σ (≤ 1.12σ for the
    connected 4-point).  Non-Gaussianity is set by the single
    dimensionless knob :math:`n = \nu\sigma_t\sigma_x` at fixed
    :math:`\kappa^{(2)}` (skewness :math:`\propto 1/\sqrt{n}`);
    across :math:`n \in \{0.25, 1, 4\}` the measured ratio is 4.0000
    against 4.0000 predicted.
  - **Level B** (:math:`F \neq 0`) computes all three contributions
    to the cross correlator :math:`\xi_{01} = F\kappa^{(3)} +
    F^3\kappa^{(3)} + F^3\kappa^{(5)}`, so both the leading
    :math:`F` correction and the neglected-cumulant ladder term are
    computed (7.9 % and 0.094 % of the :math:`F\kappa^{(3)}` term at
    :math:`t = 3`).  It agrees with an ETD simulation within 0.90σ at
    every time.

  Open: ``examples/demo3/README.md``, and
  ``examples/demo3/INTERPRETATION.md`` for the full validation
  ledger and error budget.  The L2 configs are
  ``examples/demo3/config_FK.yaml`` (order 2) and
  ``examples/demo3/config_F3K.yaml`` (order 4).

**examples/demo4**: compound-Poisson noise asymmetric in points and components
  Events drive both components with their own amplitude, width and
  time profile (white or exponential pulses), so every cumulant is
  symmetric only under joint permutations of (component, point)
  pairs, and the drift tensor has no index symmetry.  In demos 1-3
  every cumulant was :math:`\delta_{a\ldots}` times a function
  symmetric in its points, the configuration in which the leg-order
  defect of 0.4.2 gave the right answer; on the code before that fix
  demo 4 is 46.8 % off.  Level A (:math:`F = 0`) compares the 3- and
  4-point functions, for every component tuple at distinct points
  and at unequal times, with Campbell's closed form (1.4e-16 to
  1.8e-14).  Level B compares each channel of
  :math:`\langle\phi_a\phi_b\rangle` (order 0, FK3, FF, FFK4) with the
  exact moment hierarchy of the process at the observation points
  (at most 5.6e-15, except 4.0e-9 for FFK4 with exponential pulses).
  Open: ``examples/demo4/README.md``.

**examples/demo5**: white noise on every integrator, additive and multiplicative
  White noise from a ``ConstantImpulse`` matrix plus coloured noise,
  ``t_min = 0.5``, in three variants that take the ``diag_C=False``,
  ``diag_C=True`` and ``iso_C=True`` paths, against the moment
  hierarchy of the Markov embedding: Gauss-Legendre agrees to 1.4e-15
  at every order up to 4, ``nquad`` to 4.3e-16, the QMC routes to
  their sampling error.  Part B adds
  multiplicative white noise at L0 (local vertices with two ψ legs),
  on scalar and matrix R.  On the code before the fixes of
  2026-09-11 the same scripts fail where each fix says they should:
  ``iso_C`` by factors 2 to 8, the diag-C fast path by 64 %, the
  repeated R pair by up to 6.7 %.  Open: ``examples/demo5/README.md``.

**examples/demo6**: repeated and static non-local vertices, cubic plus quartic drift
  Five structures the package supports and no test had evaluated: two
  copies of one non-local vertex (the order-2 six-point function, static
  and ``equal_time``), a static (ndarray) non-local coupling, ``m = 5``,
  ``m = 2``, and a quartic local vertex next to a cubic one.  The
  references are the closed form of the model (the sum over the ten
  splits of six points into two triples), Campbell's theorem through
  demo 4, and a moment hierarchy that observes at several times by
  freezing each point after its own time.  Worst relative difference
  5.9e-16 (static copies, Gauss-Legendre), 9.7e-16 (``equal_time``
  copies), 1.0e-15 (quartic next to cubic) and 2.9e-16 (the ``m = 2``
  vertex, whose order-1 contribution is the C of that noise).  Two
  copies of an ``equal_time`` vertex are 40 % off on the code before
  this demo found the merge defect.  Open: ``examples/demo6/README.md``.

**examples/demo7**: observables in space, angle and time
  R is local in space and the local vertices act at one point, so an
  n-point function at the observation points reduces to a
  finite-dimensional Itô SDE there whose noise covariance is the
  spatial kernel at their separations: one reference covers
  translation, rotation and general homogeneity, any spatial kernel and
  any dimension.  It checks the two-time
  :math:`\langle \phi_a(x, t) \phi_b(y, t') \rangle` at
  :math:`a \neq b`, :math:`r \neq 0`, :math:`t \neq t'`;
  ``LegendreAngular`` with four coefficients at three angles (every
  earlier test used one, where C does not depend on direction);
  ``CustomKernel`` and ``GeneralKappa2`` through the package's own C
  tables; 3-D positions with a callable ``κ³``; ``integrate_over``; and
  the three-point function at order 2.  Worst relative difference
  3.9e-08 (two-time, Gauss-Legendre), 2.6e-07 (four Legendre
  coefficients), 6.5e-08 (Gaussian tables) and 4.2e-16 (3-D shot
  noise).  No route it accepts returned a wrong number; it measured the
  QMC bias floor, and the Gauss-Legendre rate at a fixed external time
  that the domain cut of 2026-09-12 removed (its two-time channel is at
  machine precision from 8 nodes since).
  Open: ``examples/demo7/README.md``.

**examples/demo8**: time-dependent coefficients and non-exponential dynamics
  The four routes that leave the constant-drift, exponential-kernel
  family: a callable ``DiagonalA.gamma``
  (:math:`\gamma(t) = [1 + 0.5\sin t,\; 0.6 + 0.3\cos 2t]`, unequal
  and time-varying, with :math:`t_{\min} = -1.3` and :math:`0.7`); an
  ``ExplicitR`` carrying the response of a damped oscillator, which
  changes sign inside the window; ``CustomKernel`` with a Matérn-3/2
  and a damped-cosine covariance, each the stationary covariance of a
  2-D linear SDE, plus ``GaussianTemporal``, which has no finite
  embedding; and a ``CustomImpulse`` whose amplitude
  :math:`s_a(t)` varies in time.  The reference is the moment
  hierarchy of the embedding, whose generator now depends on time and
  is integrated with ``solve_ivp`` (DOP853, ``rtol = 1e-12``); for the
  Gaussian kernel it is the order-1 and order-2 diagrams contracted by
  hand with ``C`` in closed form (``erf``).  Given the exact ``C``,
  Gauss-Legendre at 12 nodes agrees to 1.3e-13 (a), 6.5e-08 (b, 1.9e-15
  at 20 nodes), 2.4e-13 (c) and 1.4e-13 (d), and ``nquad`` with a
  matrix R to 1.9e-09.  The demo also measures what the package's own
  ``C`` table costs in accuracy where the kernel kinks ``C``.  Open:
  ``examples/demo8/README.md``.

Demos 4 to 8 use ``examples/reference/ito_moments.py``: the moment
hierarchy of a finite-dimensional polynomial Itô SDE with jumps,
solved order by order in the couplings.  It imports nothing from
sft-wick, and ``tests/test_ito_moments_reference.py`` pins it against
closed forms.  Demo 8 extends it to a generator that depends on time
(``examples/demo8/time8_reference.py``).

Two more modules sit in ``examples/reference/``.
``hormander_moments.py`` is demo 5's multiplicative-noise reference: it
builds the same hierarchy from the drift and the noise columns as
written, in Hörmander form for the Stratonovich reading, so the
noise-induced drift is never formed on the reference side.
``decaying_drift.py`` is a quadratic drift decaying in time, the
reference behind ``tests/test_local_callable_coupling.py``.

Random models against an exact reference
-----------------------------------------

The demos fix their models by hand.  ``validation/`` draws models at
random, from a seed, compiles each into the moment hierarchy of its Markov
embedding, and compares the package with it channel by channel on
Gauss-Legendre, QMC and ``nquad``.  The oracle shares no code with the
package, and a test walks its imports to keep it so.  :doc:`oracle`
describes the oracle, the fuzzer and its runs, among them a replay on the
0.4.2 release that finds the errors 0.5.0 to 0.7.0 fixed.

Mutants against the test suite
------------------------------

``tools/mutation_check.py`` applies one source edit at a time, runs the
tests named for it and reports whether they fail.  :doc:`mutation`
describes the verdicts, the kill matrix and how the tool makes sure the
mutated tree is the one imported.

Tests that fail before their fix
--------------------------------

``tools/parent_gate.py`` runs the tests a change adds or modifies on its
parent's source: ``src/`` from the parent, everything else from the change.
A fix's test should fail there with an assertion.  :doc:`parent_gate`
describes the verdicts, what the gate cannot judge, the pull-request
workflow and a replay over the fix commits of the history.

Running the tests
-----------------

.. code-block:: bash

   # Deductive core (fast, <10 s, Phase 1 only)
   pytest tests/test_deductive_expansion.py -v

   # Full numerical deductive suite (includes Phases 2–7, ~2 min)
   pytest tests/test_deductive_numerics.py -v

   # Workflow + config + time-dependent-A tests
   pytest tests/test_workflow.py tests/test_workflow_config.py \
          tests/test_diagonal_A_time_dependent.py -v

   # Everything CI runs, heavy tests included
   # (per-file test counts: docs/verification/catalog.rst)
   pytest tests/ -m "not slow" -n auto --dist worksteal

   # Demo notebooks (minutes)
   cd examples/demo1 && python run_simulation.py --n_real 5000 && \
       jupyter nbconvert --to notebook --execute analysis.ipynb

   cd examples/demo2 && python run_simulation.py --n_real 200000 --alpha 0.6 && \
       jupyter nbconvert --to notebook --execute analysis.ipynb

   # Demo 3: scripts, not a notebook (~3 min + ~6 min)
   cd examples/demo3 && python level_a.py && python level_b.py

   # Demos 4 to 8: exact references, no simulation
   cd examples/demo4 && python level_a.py && python level_b.py && \
       python poisson_level_b_order4.py
   cd examples/demo5 && python run.py && python multiplicative.py
   cd examples/demo6 && python vertex6_repeated.py && \
       python vertex6_interacting.py && python vertex6_cubic.py && \
       python vertex6_high_cumulants.py && python vertex6_gaussian_vertex.py
   cd examples/demo7 && python space7_run.py && python space7_shot3d.py
   cd examples/demo8 && python time8_run.py

For the detailed per-test matrix, tolerances, and design rationale,
see :download:`deductive_verification.md <../deductive_verification.md>`
at the project root.  Test code links back to it when explaining a
specific check.
