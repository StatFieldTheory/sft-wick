#!/usr/bin/env python
"""Generate ``docs/verification/catalog.rst``: what the test suite checks.

For every ``tests/test_*.py`` the catalogue records the subject area,
what is checked, the independent reference it is checked against, the
tolerance, and the number of collected tests (parametrised cases
included, taken from ``pytest --collect-only``).

When ``docs/verification/kill_matrix.json`` exists (written by
``tools/kill_matrix.py`` from a sweep of the mutation corpus), every table
gains a column with the number of corpus mutants under which a test of the
file failed, and the page ends with the mutants no test killed.  Without the
file the page has neither.  When ``docs/verification/blind_spots.json``
exists (written by ``tools/degeneracy_witness.py``), the page ends with a
table of the historical mutants each demo configuration sees and is blind to,
and when ``docs/verification/generated_kills.json`` exists (written by
``tools/generated_kills.py``), with the drawn case that kills each of them.

The descriptive columns come from :data:`FILE_META` below, a curated
table, because "what reference does this test use" is not something a
script can read off reliably.  :data:`REFERENCE_KIND` names the kind of
that reference for every file, one of :data:`REFERENCE_KINDS`; the page
defines the kinds, counts them and lists the files with none, and
:func:`render` refuses a test file without a kind or with an unknown one.
The counts are always measured.
The test ``tests/test_catalog_current.py`` regenerates the page and
fails when it differs from the committed one, or when a test file has
no entry here, so the catalogue cannot silently go stale.

Run::

    python tools/gen_test_catalog.py          # rewrite the .rst
    python tools/gen_test_catalog.py --check  # exit 1 if it is stale
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "verification" / "catalog.rst"
KILL_MATRIX = ROOT / "docs" / "verification" / "kill_matrix.json"
BLIND_SPOTS = ROOT / "docs" / "verification" / "blind_spots.json"
GENERATED_KILLS = ROOT / "docs" / "verification" / "generated_kills.json"
#: The default of :func:`render`: read :data:`KILL_MATRIX` if it exists.
FROM_FILE = object()

# Subject areas, in the order they appear in the catalogue.
SUBJECTS = [
    "Symbolic engine",
    "Multiplicities and canonical forms",
    "Propagator numerics",
    "Integrators",
    "Workflow and YAML",
    "Drawing and LaTeX",
    "Spectral propagators",
    "Self-consistency",
    "Finite Gaussian observables",
    "Inference",
]

# file -> (subject, what is checked, reference, tolerance)
FILE_META: dict[str, tuple[str, str, str, str]] = {
    "tests/test_truncation_uq.py": (
        "Inference",
        "finite remainder, correlated scales, least term, Padé intervals and error budget",
        "analytic conditional scale model, Q-mixture, rational approximation and unit checks",
        "1e-13 analytical agreement, 1e-14 rational agreement and exact budget admission",
    ),
    "tests/test_estimator_covariance.py": (
        "Inference",
        "covariances of lagged, weighted and pinned field products; separated Gaussian Fisher terms",
        "exact Brownian and matrix normal likelihood calculations",
        "2e-15 absolute Brownian covariance and 1e-14 relative Fisher terms",
    ),
    "tests/test_moment_emulator.py": (
        "Inference",
        "native amplitude moment polynomials, shape box, and calibrated simultaneous error estimates",
        "analytic polynomial and independent calibration witnesses",
        "exact amplitude dependence and test-specific numerical tolerances",
    ),
    "tests/test_jax_wickir.py": (
        "Integrators",
        "optional binary64 JAX lowering, causal and diagonal domains, autodiff, "
        "dense covariance component routing, fixed-time sweeps, unsupported WickIR, "
        "traceable native response tables",
        "exact Brownian moments and derivatives; closed-form NumPy GL and SciPy response splines",
        "1e-13 absolute for Brownian checks, 1e-12 relative for table values",
    ),
    "tests/test_wickir_gl_jax.py": (
        "Integrators",
        "point-bound WickIR clock regions and component routing, numerical admission, "
        "and ordered NumPy and XLA diagram estimates through fourth order",
        "native ordered GL and the signed Brownian mean",
        "exact NumPy bytes and 1e-13 relative XLA differences",
    ),
    "tests/test_sweep_threads.py": (
        "Workflow and YAML",
        "thread executor selection, GIL and shared-cache admission, ordered rows, "
        "scoped temporal reuse",
        "serial sweep with the same Gauss-Legendre nodes",
        "exact row equality and explicit rejection of unsupported inputs",
    ),
    "tests/test_factorized_coupling.py": (
        "Integrators",
        "original static monomial snapshots, lazy true ndarray materialization, "
        "sign-agreeing and long sums, sums with opposite signs declined, underflow ranges, "
        "runtime layouts and refusals, budget failures, pickle boundaries",
        "ordered DiagramTerm component evaluation; Fraction sum over monomials",
        "exact materialized dtype/bytes and fallback results; documented error bound",
    ),
    "tests/test_factorized_public.py": (
        "Workflow and YAML",
        "factorized preparation via public GL/QMC, complete expansion/sweep/YAML rows, "
        "worker serialization and scalar budget feedback; the materialization "
        "raise below 256 KiB stated in the workflow guide and the API page",
        "ordered complete values/errors/axis metadata and public custom builder witnesses",
        "1e-12 relative / 1e-14 absolute complete results; exact metadata",
    ),
    "tests/test_propagator_cache_identity.py": (
        "Propagator numerics",
        "full native content identities, response/callback bypass, mutation and protocol safety",
        "disk reuse/miss witnesses, exact array bytes and hostile custom accessors",
        "exact native identities and explicit callback response values",
    ),
    "tests/test_execution_controls.py": (
        "Workflow and YAML",
        "L0/L1/YAML execution choices, upfront contracts, serial lifetime and error "
        "cleanup, real dense admission, subclass and instance-helper dispatch, fixed comparison "
        "promise and loky parity",
        "native DiagramTerm complete values/errors, deterministic counting callbacks, "
        "IEEE float-bit signatures and configured-module nonexecution witnesses",
        "exact cache/default/worker results; 1e-12 relative / 1e-14 absolute dense cases",
    ),
    "tests/test_propagator_lookup_cache.py": (
        "Propagator numerics",
        "explicit fixed-model batch lookup promise, exact typed keys, bounded LRU, "
        "copies/layout/read-only outputs, invalidation, reentrancy and serialization",
        "deterministic counting callbacks, stateful bypass witnesses, exact native byte/layout checks",
        "exact outputs and retained raw-byte/4096-entry bounds; no RSS claim",
    ),
    "tests/test_dense_contraction_backend.py": (
        "Integrators",
        "einsum backend admission: coefficient phase rule, zeros, pins/repeated labels, "
        "diagonal/index-free/partial-support kernels, overflow decline, ranges near the "
        "underflow limit admitted and products that can underflow declined, "
        "dtype/budget/error-policy declines, cost rule on small fixtures",
        "Fraction sum over component assignments with the ordered semantics; ordered fold",
        "documented bound 1.01 (m + q + A T) u S; 1e-12 relative to ordered",
    ),
    "tests/test_contraction_admission_rules.py": (
        "Integrators",
        "admission rules of the einsum and factorized backends one at a time: smallest "
        "nonzero magnitude of a mixed-sign array (negative, positive, subnormal, beside "
        "zeros and -0.0) and the underflow declines it decides, sum headroom on both "
        "sides of the overflow limit and an ordered sum that overflows under "
        "over='raise', structural zeros (distinct fixed components, conflicting pins), "
        "factor-sign proof for one-signed tensors in monomials of opposite sign",
        "magnitudes sorted in Python; Fraction sum over component assignments; ordered "
        "fold and its floating-point error",
        "exact equality of ranges; documented bound 1.01 (m + q + A T) u S; identical value "
        "or error where a backend declines",
    ),
    "tests/test_contraction_error_bound.py": (
        "Integrators",
        "error-bound contract of the einsum and factorized backends on generic signed N = 3 "
        "diagrams, non-finite values behind zeros, overflow and underflow-risk declines, "
        "monomials of opposite sign declined, unsupported diagonal R entry, no -0.0, "
        "planner workspace of a four-tensor monomial, live-assignment count and "
        "coefficient zero pattern, cost-rule decline of a 64-monomial sum, admission on "
        "L1 diagrams, values a diagonal C table multiplies by zero (NaN, inf, overflow) "
        "declined with the ordered errors, values behind an R-support pin admitted, "
        "R factors multiplied before a later support excludes them declined, "
        "sign check and factor-sign proof on both sides of the work limit, N = 17 sums "
        "beyond it, a summation index only a single-label or scalar R carries declined "
        "(kernel level and a real scalar-R cache), rationals and prefactor counted one "
        "at a time (cancelling scales declined with the ordered value or error, both "
        "sides of the exponent limits 1020 and -1021), a factor pair i i with a float "
        "coefficient raising the ordered TypeError, monomials of 5 and 9 inexact rationals "
        "with every rounding in one direction (above 1.01 (m + A T) u S on every path), an "
        "index-free R whose NumPy trace cancels to 0",
        "Fraction sum over component assignments (dense and summed monomials), ordered fold",
        "documented bound 1.01 (m + q + A T) u S with S from the summed coefficient; 1e-12 "
        "relative where a decline keeps the ordered value; L1 diagrams 1e-12 of the largest",
    ),
    "tests/test_contraction_workspace_budget.py": (
        "Integrators",
        "contraction_max_bytes bounds every array of an einsum or factorized call: each "
        "call run at the smallest budget that admits it (found by bisection) on diagrams "
        "captured from Expansion.evaluate (N = 2, 3, 5; orders 2 and 4; diag_C off and on; "
        "pinned components) at 16, 256 and 8192 samples, kernel layouts (full, diagonal, "
        "partial-support, index-free, pinned delta, R trace, five and six indices; real and "
        "complex coefficients, C-ordered, Fortran-ordered and strided) and factorized "
        "monomials and sums with full and partial R supports; some calls at "
        "numpy.setbufsize(32) and 2**20; range scan in blocks against the whole array",
        "tracemalloc peak of the call; numpy whole-array maximum and smallest nonzero magnitude",
        "peak <= budget + 16 KiB + 512 bytes per einsum operand for Python objects (measured "
        "excess at most 21040 bytes, 32 operands); exact equality of ranges",
    ),
    "tests/test_resum.py": (
        "Workflow and YAML",
        "Borel–Padé bands for quartic OU, exact ray projection, ensemble and bootstrap "
        "refusals, and resummed YAML output",
        "finite-volume Fokker–Planck, tagged Itô moment hierarchy, and factorial growth",
        "coefficient agreement 1e-8 (quartic OU) and 1e-12 (two vertex ray), "
        "band coverage with half-width below 3%, positive-axis pole mutation",
    ),
    "tests/test_resource_controls.py": (
        "Workflow and YAML",
        "pure configuration resource scopes and conditional/bypass statuses; connected dry-run target",
        "callback nonexecution witnesses, grid cardinality and connected Gaussian zero coefficients",
        "exact status, callback and diagram-count checks",
    ),
    "tests/test_resource_compare.py": (
        "Workflow and YAML",
        "strict resource variants, complete ordered result/stability gates, input protection "
        "(duplicate keys, also in merged mappings, compared as the document read them; "
        "a document read as plain YAML reads it, each key once; a value holding itself), "
        "fresh serial measurement and failure receipts",
        "adversarial metadata/error/cancellation/nonfinite/overflow probes; true GL/QMC subprocesses and stale-bytecode witness",
        "exact repeat/QMC gates; explicit 1e-12 relative and 1e-14 absolute GL budget",
    ),
    "tests/test_deprecation.py": (
        "Workflow and YAML",
        "call behavior, warning metadata, and the replacement named by a tombstone",
        "a decorated test function with a known result and message",
        "exact",
    ),
    "tests/test_version_compare.py": (
        "Workflow and YAML",
        "version drift reporting, physical coordinates, isolated installs, "
        "QMC movement declarations, independent reference direction, calibrated replacement, worker refusal and input protection",
        "toy installs, floating-point neighbors and two physical workflow mutations with analytical references",
        "exact decisions; test boundaries at the 4.5e-16 relative budget",
    ),
    "tests/test_qmc_coupling_chunks.py": (
        "Integrators",
        "explicit coupling-only QMC partitions, sample order and whole-batch "
        "statistics/phase/support, callback protocol and L0/L1/L2/joblib forwarding",
        "elementary constant/polynomial integrals; original full QMC output and "
        "independent sample statistics; malformed and excluded callback witnesses",
        "exact paired finite cases; explicit analytic and extreme-range budgets",
    ),
    "tests/test_qmc_replicas.py": (
        "Integrators",
        "independent Sobol scrambles under a fixed total budget, grouped error, "
        "seed replay, weight diagnostics and refusal in Python and YAML",
        "explicit legacy draws, algebraic spread and weight-moment references",
        "1e-14 relative; exact parallel replay",
    ),
    "tests/test_ou_uniform_factors.py": (
        "Propagator numerics",
        "equal-rate OU factor compression, full real/complex tensors, support, "
        "chunks, immutable metadata, output budgets and extreme component guards",
        "original uncompressed arithmetic; independent common-time quadrature; "
        "untimed transcendental operand-shape witnesses",
        "exact bytes/errors/state; 1e-13 relative / zero absolute quadrature",
    ),
    "tests/test_scalar_coupling_reads.py": (
        "Symbolic engine",
        "assignment-local converted scalar read reuse, live bindings, ordered "
        "phases/dtypes/errors, arithmetic/module/helper hooks and native dtype/layout guards",
        "original ordered scalar interpreter and preceding public binding policy; "
        "complete-query indexed-read witness",
        "exact output dtype/bytes, error text, state and hook/read counts",
    ),
    "tests/test_quadratic_white_reference_parity.py": (
        "Finite Gaussian observables",
        "OU private scratch and fourth-order native ordered-prefix reuse; "
        "bounded memory/protocol bypass, scalar order, range fallback and input state; "
        "mixed cumulants keep the frozen bits or round correctly; the 0.7.0 "
        "cancellation threshold at 1e-10 of the Frobenius bound, from both sides",
        "source-pinned frozen reference implementation with exact bytes/error args; "
        "independent Gauss-Hermite central cumulants, native matmul line witnesses "
        "and Python-int and Fraction mixed contractions",
        "exact byte/error/state/count parity; 3e-12 relative / absolute GH",
    ),
    "tests/test_ou_white_cumulant.py": (
        "Propagator numerics",
        "static bare white cumulants with constant diagonal OU response, "
        "scalar/batch support, extreme scales, guarded workflow absorption, "
        "mixed/repeated vertices and immutable bounded snapshots",
        "independent scipy common-time quadrature and 180-digit mpmath; "
        "nonzero raw equal-time GL/QMC/nquad workflow controls",
        "1e-13 ordinary integrals / 2e-12 extreme scales; explicit workflow tolerances",
    ),
    "tests/test_gaussian_quadratic_reuse.py": (
        "Finite Gaussian observables",
        "identical ordered word reuse, selected mixed/Taylor query snapshots, "
        "multiplicities, exact numerical failures, bounded keys and immutable serialization",
        "independent Gauss-Hermite moments with set-partition cumulants; "
        "analytic scalar cases and test-only contraction counts",
        "3e-12 relative / 3e-12 absolute GH; exact state, errors and operation counts",
    ),
    "tests/test_connected_target.py": (
        "Symbolic engine",
        "occurrence-connected targets, hyperedge ownership, early arity pruning, "
        "label collisions, normalized formal cumulants, scalar coupling indices, "
        "cache/YAML separation, structural-zero scans and weak-noise tree selection",
        "independent moment partitions, formal vacuum normalization, analytic "
        "nonlinear moment coefficients, independent two-component Itô cumulants "
        "and frozen default-source probes",
        "Exact ordered structure. Absolute tolerance of 1e-8 for weak-noise "
        "coefficients and loop controls. Explicit tolerances in other cases.",
    ),
    "tests/test_quadratic_mixed_exactness.py": (
        "Finite Gaussian observables",
        "certified mixed cumulants and joint coefficients through the public "
        "dispatcher: structural zeros (also when magnitudes withhold the error "
        "bound), symmetry and near zeros at N up to 500, ring and endpoint-chain "
        "cancellation swept across the admission threshold, extreme and subnormal "
        "scales, chain terms that are not zeros, endpoint underflow, the 0.7.0 "
        "underflow and cancellation gates and the refused-evaluation fallback, a "
        "caller's raising NumPy error state, dense queries at N = 1500, decaying "
        "couplings below the full exact cost and the recorded work-bound refusal",
        "independent Fraction contractions; block, rank-one and reversal-parity "
        "closed forms; float64 and exact methods evaluated separately",
        "exact zeros, correctly rounded or certified 1e-12 relative values",
    ),
    "tests/test_quadratic_exact_contraction.py": (
        "Finite Gaussian observables",
        "exact evaluator and rounding certificate of mixed contractions, bypassing "
        "the dispatcher: a caller's raising NumPy error state, float64 digit-width "
        "boundaries, narrow digit slices, a corrupted BLAS slice product, the "
        "documented error formula term by term, certificate validity across the "
        "admission threshold, dense work and memory estimates and the documented "
        "memory-refusal onsets",
        "independent Fraction and Python-int contractions; rank-one closed forms; "
        "the docstring formula over all n! words",
        "exact rational equality; certificate equality with the formula",
    ),
    "tests/test_quadratic_mixed_rounding.py": (
        "Finite Gaussian observables",
        "correct rounding from arrays cut to their leading bits, bypassing the "
        "dispatcher: dropped part within its bound on graded, decaying and "
        "subnormal arrays, the cut at its slice boundary, the bound against a "
        "closed form, the fall-back at a rounding tie, wrong magnitude estimates "
        "and a work limit that refuses only the full evaluation",
        "independent Python-int contractions; constant-matrix closed form; an "
        "exact midpoint between two float64 values",
        "exact rational bounds; bitwise correctly rounded values",
    ),
    "tests/test_quadratic_symmetrization.py": (
        "Finite Gaussian observables",
        "symmetric part of declared quadratic matrices: exactly symmetric "
        "matrices with odd subnormal and lowest-binade entries kept, exact "
        "power-of-two whitening, mean shifts, declared-observable cumulants, "
        "nonsymmetric pairs rounded once, refusal of a symmetric part with an "
        "unrepresentable entry below 2**-1022 at every constructor when every "
        "entry is below 2**-1022 (both sides of that threshold), correct "
        "rounding beside a normal-range entry, W A W of wide Gaussian kernels "
        "on Gauss-Legendre, Simpson and trapezoid grids and K D K / S K S "
        "products prepared, a whitened matrix rounded without refusal, a "
        "raising NumPy error state, both averaging methods at the 2**-900 "
        "switch, earlier bits on inputs whose halves are exact in C order, "
        "Fortran order and transposed views on both sides of N = 181/182, "
        "and the peak temporary memory of a triangular declaration",
        "independent Fraction arithmetic on the declared arrays and the joint "
        "CGF of Gaussian quadratic forms; NumPy traces of the matrix formed "
        "symmetrically; source-pinned frozen preparation; tracemalloc peak "
        "of the earlier expression",
        "exact bytes; correctly rounded or certified 1e-12 relative cumulants; "
        "1e-12 / 1e-11 against the traces; peak at most half a matrix above "
        "the earlier expression",
    ),
    "tests/test_pointwise_modes.py": (
        "Inference",
        "observed responses in the presence of independent fast or growing modes",
        "OU variance, a scaled impulse response, and a factored early/late Brownian moment on the same GL rule",
        "the retained component and its marked derivative agree with the analytic or finite-rule reference",
    ),
    "tests/test_tensor_contraction_precision.py": (
        "Inference",
        "signed contractions of time-dependent and static coupling tensors",
        "Brownian moment integrals with a unit residual after summing large signed tensor entries",
        "original-order sensitivity, polynomial coefficients and mixed derivatives reproduce the residual",
    ),
    "tests/test_distinct_damping_precision.py": (
        "Inference",
        "distinct damping rates, shared quadratic drift and nearly cancelling Brownian modes",
        "transient OU moments and integrated Brownian polynomials in two equivalent bases",
        "recover the analytic score coefficient for each represented physical law",
    ),
    "tests/test_marked_measure_precision.py": (
        "Inference",
        "marked products on short and long integration domains",
        "sixth Brownian moment derivative and exact scaling with time and diffusion units",
        "fixed integration and same-seed sampling retain the represented physical derivative",
    ),
    "tests/test_marked_contraction.py": (
        "Inference",
        "marked contractions and batch-mean errors under a change of field units",
        "independent Brownian variances and the scaling of a sample standard error",
        "finite physical derivatives and invariant unit-normalized results",
    ),
    "tests/test_sensitivity.py": (
        "Inference",
        "noise differentials, shared observation times, signed insertions and marked interaction multiplicity",
        "finite-window noise covariance, transient OU and finite-order scalar moments",
        "recover the analytic single-insertion coefficient at its original order",
    ),
    "tests/test_moment_polynomial.py": (
        "Inference",
        "tensor coordinates, cancellation across vertices and channels, and equivalent zero initial laws",
        "directly contracted moments, analytic force sums and Gaussian moment identities",
        "values, gradients and Hessians agree for zero and nonzero coordinates",
    ),
    "tests/test_path_fisher.py": (
        "Inference",
        "full-state drift scores across time and field scales, joint diffusion and complete observation",
        "finite-time OU and Brownian information; independently exponentiated polynomial generator",
        "all three orders of a three-site four-drift matrix within 1e-10",
    ),
    "tests/test_mixed_tensor_polynomial.py": (
        "Inference",
        "bare tensor coordinates alongside static and time-dependent whole-vertex amplitudes",
        "ordinary Wick contractions, equivalent covariance units and analytic tensor derivatives",
        "mixed parameter requests preserve diagram counts, values and derivatives",
    ),
    "tests/test_gaussian_quadratic.py": (
        "Finite Gaussian observables",
        "prepared finite quadratic CGFs, rings/chains, covariance support, domains, "
        "centering, noncommuting joint cumulants, quadrature conventions and spectral compression",
        "public Wick pairings, independent Gauss-Hermite moments and high-precision "
        "scalar formulas; explicit matrix identities and compression bounds",
        "exact validation/state checks; 3e-13 matrix cumulants and source-specific bounds",
    ),
    "tests/test_coupling_native_reads.py": (
        "Symbolic engine",
        "component-label core witnesses, lazy assignment-local batched reads, "
        "live inputs, hook fallback, literal and caller error order, weak provenance",
        "original ordered interpreter with explicit partial contraction; handler mutation and GC probes",
        "exact output dtype/bytes, read counts, error labels, serialization and lifetime",
    ),
    "tests/test_coupling_structure_reuse.py": (
        "Symbolic engine",
        "bounded ordered core sharing, per-call index bindings, conservative "
        "sample-zero admission, scalar-first errors, custom dispatch and precise fallback",
        "independent explicit partial contraction, scalar oracle, callback counts and source-pinned boundary probes",
        "2e-15 relative / 2e-12 absolute; exact dtype, errors, cache and fallback checks",
    ),
    "tests/test_coupling_execution_plan.py": (
        "Symbolic engine",
        "ordered native coupling lowering, phases, mutable bindings/pins, dtypes, "
        "nonfinite arithmetic, exception order, fallback and pickle",
        "independent partial tensor contraction plus original ordered leaf semantics",
        "2e-15 relative / 2e-13 absolute; exact dtype, errors and serialization",
    ),
    "tests/test_batch_reduction_reuse.py": (
        "Integrators",
        "invocation-local lazy C/R reductions, mutation and custom-array/index/"
        "helper/projector fallback, unused errors, arithmetic order and public GL/QMC",
        "explicit component contractions and independently integrated white-noise mean",
        "2e-15 scalar arithmetic; 2e-13 GL / 3e-4 QMC; exact call and exception checks",
    ),
    "tests/test_gl_external_cuts.py": (
        "Integrators",
        "fixed-time cuts on swept externals, min/max causal bounds and "
        "mixed internal/external response chains in eager/chunked GL and nquad",
        "piecewise Brownian covariance integrals, Gaussian Wick formula, "
        "exponential cumulant integral and response expansion",
        "2e-12 exponential / 3e-13 polynomial; explicit absolute near-zero bound",
    ),
    "tests/test_adaptive_gl.py": (
        "Integrators",
        "per-diagram node selection, time rescaling, resolution of interior and "
        "boundary structure, work limits and opt-in rate grading across kink partitions; "
        "all-zero samples of a factorized coefficient",
        "analytic covariance integrals, an independent long-time Itô hierarchy and "
        "second-order perturbation theory with SciPy time integrals",
        "actual error within the estimate and the requested relative tolerance",
    ),
    "tests/test_undeclared_kinks.py": (
        "Integrators",
        "detection of time-coincidence planes with pinned, swept and delayed "
        "legs, reachable orderings and chunked tensor probes",
        "piecewise polynomial and exponential integrals and a localized covariance",
        "relative error up to 3e-14 on elementary integrals, 1e-5 absolute on the "
        "localized covariance and equality with the declared split",
    ),
    "tests/test_gl_refinement_errors.py": (
        "Integrators",
        "Gauss-Legendre refinement differences on the same domain, "
        "signed sums, enhanced arithmetic budgets, YAML propagation, NPZ output "
        "and grouped error plots",
        "explicit coarse, middle and refined integrations; algebraic cancellation",
        "exact decisions and native sums",
    ),
    "tests/test_gl_chunking.py": (
        "Integrators",
        "bounded tensor-node generation, polynomial weights, lazy large "
        "theoretical grids and read-only 1D rule reuse",
        "separable polynomial integral and midpoint-rule volume",
        "2e-16; exact shape and cache checks",
    ),
    "tests/test_gl_chunked_integration.py": (
        "Integrators",
        "chunked static/dynamic GL, causal and kink domains, aliases, "
        "dense matrix propagators, fixed vectors, phase scale, API and "
        "workers, non-finite and raising blocks",
        "analytic exponential and polynomial cumulants; exact linear "
        "response Taylor coefficients; existing per-diagram paths; IEEE "
        "sum of the eager grid",
        "2e-12 independent GL references; explicit cancellation scale; "
        "QMC unchanged; exact non-finite totals and propagated errors",
    ),
    "tests/test_sweep_integrand_reuse.py": (
        "Workflow and YAML",
        "opt-in static sweep preparation, component and time routing, dynamic "
        "fallback, mutable inputs, parallel parity and guards",
        "analytic static kappa3 contraction and prescribed absorbed kernel; "
        "fresh per-diagram path",
        "1e-12 (GL) / 2e-3 (QMC); exact parity",
    ),
    "tests/test_coupling_scale_invariance.py": (
        "Integrators",
        "small indexed static/dynamic coefficients times large kernels, "
        "cancellation and nonzero phase checks",
        "ordinary multiplication and summation under reciprocal rescaling",
        "2e-15; invalid phases raise",
    ),
    "tests/test_fields.py": (
        "Symbolic engine",
        "Field / FieldOperator construction, unique UIDs, component indices",
        "specification (exact structural assertions)",
        "exact",
    ),
    "tests/test_propagators.py": (
        "Symbolic engine",
        "pairing rules: φφ→C, φψ→R, ψψ→0; Itô R(x,x)=0",
        "MSR contraction rules",
        "exact",
    ),
    "tests/test_wick.py": (
        "Symbolic engine",
        "operator-level and spatial-level Wick contraction of small products",
        "hand-enumerated pairings; the two engines against each other",
        "exact",
    ),
    "tests/test_expressions.py": (
        "Symbolic engine",
        "expression tree: hashing, equality, rational arithmetic, LaTeX",
        "specification",
        "exact",
    ),
    "tests/test_wick_ir.py": (
        "Symbolic engine",
        "WickIR round trips, conventions, and structural refusals",
        "Quickstart expansion and explicit evaluator boundaries",
        "exact",
    ),
    "tests/test_wickir_eval_records.py": (
        "Integrators",
        "WickIR input snapshots, version and phase metadata, alias validity, "
        "and comparison of the complete exported topology before integration",
        "WickIR wire conventions and explicit topology of small graphs",
        "exact",
    ),
    "tests/test_wickir_eval_quadrature.py": (
        "Integrators",
        "Causal interval bounds under time rescaling, kernel buffer ownership, "
        "component compatibility, and response-phase projection",
        "analytic causal volumes, matrix entries and phase identities",
        "floating-point analytic agreement and exact refusal codes",
    ),
    "tests/test_wickir_eval_standalone.py": (
        "Integrators",
        "standalone NumPy-only WickIR v1 second evaluator: golden fixtures, "
        "explicit wickir/v1.1 delayed-field rejection, structural divergence "
        "reporting before integration, bare-to-MSR conversions, analytic "
        "response witness, Ito exact-zero and refusal semantics",
        "closed-form analytic response integral and WickIR v1 specification",
        "1e-14 absolute analytic; exact refusal codes",
    ),
    "tests/test_wickir_eval.py": (
        "Integrators",
        "cross-implementation WickIR v1 second evaluator: three-way parity "
        "against sft_wick GL and independent Ito hierarchy, iso_C/equal-time/"
        "nonlocal/absorbed-R features, v1.1 rejection, four mutation witnesses, "
        "and refusal parity with production to_ir",
        "independent Ito moment hierarchy (validation/hierarchy.py) and sft_wick GL",
        "1e-12 relative / 1e-14 absolute parity; >1e-3 mutation witnesses",
    ),
    "tests/test_simplify.py": (
        "Symbolic engine",
        "simplification passes, diagonal / isotropic index collapse, "
        "collection by diagram",
        "hand-simplified forms; idempotence",
        "exact",
    ),
    "tests/test_perturbation.py": (
        "Symbolic engine",
        "compute_moment orders, DiagramTerm structure, coupling evaluation, "
        "response phase",
        "hand-derived expansions",
        "exact",
    ),
    "tests/test_deductive_expansion.py": (
        "Multiplicities and canonical forms",
        "every pairing at order ≤ 2 classified by vanishing reason; "
        "routing counts of spatial topologies; canonical-form deduplication",
        "brute-force Wick reference (tests/brute_wick.py, no sft-wick imports)",
        "exact",
    ),
    "tests/test_count_certificate.py": (
        "Multiplicities and canonical forms",
        "count certificates of compute_moment, compute_moment_numerical, "
        "System.expand and the routing count with certify=True: the pairing "
        "count of every vertex sequence against the standalone counter, R "
        "classes, labelled topologies, typed classes and orbit sums, both "
        "targets, the diagonal flags, the operator path, workers, both canonical "
        "methods, the expansion cache, the refusal of an empty observable; "
        "mutants of the R assignment rule, the shared-label guard and the "
        "routing of psi raise, and so does each check on the certificate's own "
        "data",
        "every pairing enumerated by tests/brute_wick.py up to 14 operators, "
        "with a union-find on owners, and every relabelling by "
        "tests/brute_relabel.py; the pruned search of the counter tests at 18 "
        "operators",
        "exact",
    ),
    "tests/test_value_certificate.py": (
        "Multiplicities and canonical forms",
        "synthetic values of emitted diagram terms, complex response phase, "
        "literal components, moment and connected targets, routing collapse "
        "with the count preserved, absorbed R on mixed vertex roles, and "
        "explicit reasons for count-only rows",
        "independent labelled Wick pair enumeration with MSR weights and "
        "an analytic single-response contraction",
        "1e-12 relative, exact count and budget status",
    ),
    "tests/test_dry_run_counts.py": (
        "Workflow and YAML",
        "exact unfiltered expansion counts printed before the only expansion, "
        "no component routing during preflight, filtered sweep estimate, "
        "order-zero class convention and multinomial weighting",
        "cubic moment and connected Wick pairing counts and typed classes, "
        "plus the three sequences of a two-vertex action",
        "exact integers and output ordering",
    ),
    "tests/test_certificate_hash_seed.py": (
        "Multiplicities and canonical forms",
        "serialized count and value certificates under five Python hash seeds "
        "for both targets and both L0 expansion paths",
        "fresh Python processes with the built-in canonical key",
        "identical JSON bytes",
    ),
    "tests/test_pairing_counter.py": (
        "Multiplicities and canonical forms",
        "counts of valid operator pairings from the standard-library counter "
        "(no psi-psi pair, no response propagator on one point, no directed "
        "response cycle): cubic, quartic and double-psi vertices by order, mixed "
        "sequences, unequal externals, external psi, three-psi and phi-free "
        "vertices, one leg per point with an owner map, labels shared by owners, "
        "moment and connected targets, direct enumeration against the subset "
        "recursion at 13 psi, input refusals",
        "every pairing enumerated and classified by tests/brute_wick.py up to 14 "
        "operators, with a union-find on owners for the connected target; a "
        "pruned search with the same rules at 18 and 20 operators; the two "
        "algorithms of the counter against each other above that",
        "exact",
    ),
    "tests/test_typed_canonical_key.py": (
        "Multiplicities and canonical forms",
        "typed canonical keys of compute_moment_numerical, built-in and pynauty: "
        "class counts with two vertex types, and with one coupling name and "
        "other fields or flags; point automorphism orders without swaps of "
        "parallel propagators and their orbit sum; partition and automorphism "
        "order on engine sequences (several instances of one non-local vertex "
        "included), on regular graphs that colour refinement cannot split and on "
        "an R cycle against its reverse; a join of two strongly regular graphs "
        "under 20 relabellings; all 738,900 cubic topologies at order 6 (heavy); "
        "equal coupling values within a class; a time cap, in a child process, "
        "on a symmetric star and on R self-loops beside R 2-cycles; one block "
        "per class in the engine output; the term order of one local vertex "
        "type; degenerate vertices accepted",
        "every relabelling tried by tests/brute_relabel.py (itertools only, no "
        "sft-wick imports); pynauty's group order of the dummy-node graph; the "
        "two methods against each other; the term order of the previous key",
        "exact; coupling values within a class to 1e-12; 0.2 s per key, 30 s "
        "per child process",
    ),
    "tests/test_canonical_method.py": (
        "Multiplicities and canonical forms",
        "method selection of the typed canonical keys (pynauty present, missing, "
        "broken or too old; the warning names the caller); key tags, layout "
        "digests and the refusal of mixed keys; invalid topologies and "
        "sequences with no complete pairing refused; keys of another pynauty "
        "build refused; keys and term order under three hash seeds; pinned key "
        "digests of engine and hand-built graphs; import rules",
        "fake pynauty packages on the path; subprocesses with their own hash "
        "seeds; pinned digests",
        "exact",
    ),
    "tests/test_certify_imports.py": (
        "Multiplicities and canonical forms",
        "sft_wick/_certify.py imports only the standard library and no sft_wick "
        "module (an AST walk over import statements, relative imports and "
        "import calls, which must name a literal module); loading the file by "
        "path and counting loads no "
        "sft_wick module and no third-party module",
        "the import statements; sys.modules of a fresh interpreter",
        "exact",
    ),
    "tests/test_diagrams.py": (
        "Multiplicities and canonical forms",
        "FeynmanDiagram canonical form and isomorphism deduplication",
        "isomorphic relabellings hash-compare equal",
        "exact",
    ),
    "tests/test_eval_symbolic_batched.py": (
        "Symbolic engine",
        "batched symbolic evaluator of coupling sums",
        "scalar evaluator on the same expressions",
        "exact / 1e-12",
    ),
    "tests/test_latex_local_coupling.py": (
        "Drawing and LaTeX",
        "local couplings render without a spurious spacetime argument",
        "regression (referee-reported rendering)",
        "exact",
    ),
    "tests/test_deductive_numerics.py": (
        "Propagator numerics",
        "C from ∫∫RκR: closed form vs dblquad, spline tables, spatial "
        "homogeneity modes, white noise, QMC vs nquad, parallel vs serial",
        "closed-form OU C; domain-split dblquad at 1e-12; alternative " "backends",
        "1e-8 (quadrature) / 1e-2 (spline, QMC)",
    ),
    "tests/test_c_propagator_gauss_legendre.py": (
        "Propagator numerics",
        "Gauss-Legendre C quadrature with the diagonal split, "
        "translation and rotation kernels, table builds, speed",
        "dblquad",
        "1e-4",
    ),
    "tests/test_closed_form_dispatch_boundaries.py": (
        "Propagator numerics",
        "built-in closed form vs Gauss-Legendre vs dblquad at the "
        "dispatch boundary cells (ridge, t→t_min, t_max, γ=1/σ_t, r=0, r_max, "
        "per-component γ, t_min≠0, white noise); dispatcher choices; "
        "native warm diagonal batches across chunk boundaries and input layouts",
        "each method against the others; analytic stationary limit; unchunked CLI covariance",
        "1e-10 (GL) / 1e-8 (dblquad); exact batch parity",
    ),
    "tests/test_carma.py": (
        "Propagator numerics",
        "positive spectral AAA and finite real CARMA compression; exact Matérn and "
        "damped cosine; Gaussian global error and finite-start covariance; "
        "zero-cusp failure witness; asymmetric order-two moment",
        "analytic spectra and erfcx covariance; independent polynomial Markov hierarchy",
        "1e-12 / 1e-8 / 1e-11",
    ),
    "tests/test_diagram_ode.py": (
        "Integrators",
        "per-diagram second-order ODE at equal and unequal observation times, "
        "white-noise source terms, physical unit scaling, and bounded solver admission",
        "fixed high-order split Gauss-Legendre; independent white-noise Itô polynomial",
        "1e-12 absolute; shape and fail-closed model/step-budget checks",
    ),
    "tests/test_panel_recursion.py": (
        "Propagator numerics",
        "adaptive two-time panel quadrature; transpose and diagonal split witnesses; "
        "known response and kernel scales; physical auxiliary knots, ordered queries, "
        "spatial tables and closed-form precedence",
        "closed forms and independent dblquad; explicit unsupported-mode failures",
        "1e-12 (closed-form and routing checks) / 1e-10 (dblquad)",
    ),
    "tests/test_propagator_dispatch.py": (
        "Propagator numerics",
        "separable-kernel shared temporal table, time-symmetric build, "
        "auto node-count selection, progress reporting",
        "per-r full build; dblquad",
        "1e-12 / 1e-6",
    ),
    "tests/test_c_table_certificate.py": (
        "Propagator numerics",
        "C-table time, space and node probes, atomic publication, lazy cache keys, "
        "concurrent per-key construction, helper bindings, spatial-unit changes and diagonal table storage",
        "analytic covariances; independent refined quadrature; failure injection; "
        "warm lookups, runtime type hints and interpolator binding after sampling",
        "declared threshold and rollback invariants",
    ),
    "tests/test_evaluate_interpolation_accuracy.py": (
        "Propagator numerics",
        "linear vs cubic C-table interpolation on steep tails",
        "closed form",
        "recorded bounds",
    ),
    "tests/test_dt_discretization.py": (
        "Propagator numerics",
        "the propagators.dt knob converges the spline table",
        "finer grid",
        "convergence order",
    ),
    "tests/test_diagonal_A_time_dependent.py": (
        "Propagator numerics",
        "time-dependent γ(t) via the integral of its cubic spline; R at the "
        "default cache grid and O(h⁴) convergence of Γ",
        "constant-γ closed form; explicit R; analytic Γ of a sinusoidal rate",
        "1e-6 / 1e-3 (default grid)",
    ),
    "tests/test_kernel_argument_copies.py": (
        "Propagator numerics",
        "GeneralKappa2 and CustomImpulse callables that write into their "
        "position arguments, at 3-D, 1-vector and scalar positions, on "
        "gauss_legendre and dblquad, at L0, at L1 order 0 and in the "
        "transposition probe; a vectorised closed-form C that fills and "
        "returns one buffer, at order 2 under diag_C true and false on "
        "qmc_vectorized and gauss_legendre; an L0 coupling callable that "
        "returns one buffer, vectorised and per sample, on three integrators; "
        "a kappa2 that returns one buffer, in the cusp and transposition "
        "probes and in integrate_two_point_qmc; a dense ExplicitR that "
        "returns one buffer, in the Gauss-Legendre C quadrature with and "
        "without white noise and in the YAML R probe",
        "erf inner and scipy quad outer time integral of the Gaussian "
        "temporal kernel plus a quad white-noise term; the same kernel "
        "without writes; the same hook, coupling or kernel with a fresh "
        "array, and per sample",
        "1e-12; 5e-4 through the 10 x 10 table; bit equality",
    ),
    "tests/test_custom_cache_aliasing.py": (
        "Integrators",
        "a 0-d array t_max with an R_time that writes into its time argument, "
        "in select_gl_node_count and the lazy general and translation tables; "
        "C_value with object-dtype positions and a C hook returning one "
        "buffer, at L0 and L1; legacy-table lookups returning one buffer; "
        "user-written caches (subclass, subclass with "
        "the lookup bank, forwarding wrapper) whose C_diagonal_batch, "
        "C_matrix_batch, C_at_batch or R_matrix_batch return one buffer, on "
        "gauss_legendre and qmc_vectorized at order 2, in "
        "integrate_two_point_qmc and in the zero-dimensional branch; batch "
        "methods writing into their time arguments; a C_at_batch writing into "
        "its position arguments, through Expansion.evaluate, C_value and "
        "integrate_two_point_qmc; a C_value or C_diagonal writing into its "
        "position arguments, at order 0 on every integrator, at order 2 on "
        "qmc_scalar, in integrate_two_point_qmc and in the legacy "
        "precompute_C_table; the legacy table with a 0-d array t_max; "
        "read-only time arrays into every batch method on every path (C_value "
        "and C_diagonal, the zero-dimensional branch of three integrators, "
        "the translation fallback of C_at_batch) and into _lazy_lookup and "
        "_on_diagonal overrides, also from direct C_value and C_diagonal "
        "calls with 0-d times, with the caller's arrays left writable; an "
        "R_product writing into its times dict, on five integrators, in a "
        "direct DiagramIntegrand.evaluate and in make_scipy_integrand",
        "erf inner and 48-node Gauss-Legendre outer time integral of the "
        "Gaussian temporal kernel with a dense R, checked against scipy "
        "dblquad; the same cache returning fresh arrays and reading its "
        "arguments only; the plain R with a float t_max",
        "1e-13 off the legacy grid; 1e-12; 1e-6 at table nodes; 2e-4 through "
        "the 16 x 16 table; 1e-4 through the 20 x 20 legacy table; bit "
        "equality; ValueError on a write",
    ),
    "tests/test_trusted_cache_delegates.py": (
        "Integrators",
        "package cache methods trusted by identity whose delegates a subclass "
        "overrides: a SpectralPropagatorCache _c_matrix writing into its "
        "positions, at orders 0 and 2 on gauss_legendre, qmc_vectorized and "
        "qmc_scalar, an nquad sweep and without a table; _assemble_C, "
        "_lazy_lookup and _closed_form_at_batch_diag returning one buffer, "
        "with and without the lookup bank and in integrate_two_point_qmc; an "
        "override in front of _C_value_direct writing into its positions; "
        "direct C_value and C_at_batch calls with a writing or buffered "
        "_c_matrix, _lazy_lookup or _closed_form_at_batch_diag",
        "closed-form spectral C of a two-node density; the erf and "
        "Gauss-Legendre C of test_custom_cache_aliasing; the same subclass "
        "without the write or the buffer; the plain cache",
        "1e-13 (closed form); 2e-4 through the 16 x 16 table; 1e-12; bit "
        "equality",
    ),
    "tests/test_d_dim_spatial.py": (
        "Propagator numerics",
        "vector positions through the L1 evaluate path; C hooks that "
        "write into their position and time arguments",
        "scalar-separation equivalent; exact time integrals of a linear C; "
        "the same hook without writes",
        "1e-10; 2e-15 to 1e-9 exact; bit equality",
    ),
    "tests/test_diag_C_offdiagonal.py": (
        "Propagator numerics",
        "off-diagonal C entries with diag_C=false",
        "closed-form cross-correlation",
        "1e-8",
    ),
    "tests/test_offdiagonal_c_tables.py": (
        "Propagator numerics",
        "full N x N C tables by quadrature (no closed form): every entry "
        "at r != 0 and at both time orders, convergence with the grid, the "
        "transposition that fills half of each table and a kernel that "
        "forbids it, and every C lookup (scalar loop, batched QMC and "
        "Gauss-Legendre, integrate_over, external_times, "
        "integrate_two_point_qmc, the legacy time table)",
        "Lyapunov equation of the Markov embedding (scipy only); the "
        "built-in closed form, checked against it; direct quadrature",
        "1e-8 (embedding) / 1e-4 - 1e-3 (tables)",
    ),
    "tests/test_min_lag_boundaries.py": (
        "Propagator numerics",
        "min-time/lag tables retain the ordered spatial arguments of an "
        "explicit earlier-first covariance, call physical kernels only "
        "inside the requested horizon, converge at both temporal corners "
        "and the upper boundary, preserve positivity under steep decay "
        "with linear interpolation, and reject the previous cache schema",
        "rank-one Gaussian covariance; exact matrix white-noise covariance; "
        "callbacks restricted to the declared time interval",
        "1e-12 (nodes) / 2e-3 (boundary, grid convergence)",
    ),
    "tests/test_table_limits.py": (
        "Propagator numerics",
        "a C lookup outside its table is refused at L0, L1 and L2 on every "
        "table kind: times on both sides, t_final only where it is read, "
        "separation past r_max, position past x_max on both sides, extreme "
        "values, rounding at a limit accepted, a sweep and the CLI stopped "
        "before their first cost; no limit on cos, on lazy positions or "
        "under c_closed_form_only; clear_cache keeps the limits of a spatial "
        "table",
        "scipy dblquad of the defining integral, sharing no code with the "
        "package, with asymmetric rates, t_min != 0 and a kernel that changes "
        "under x -> -x",
        "1e-6 at table nodes / 1e-5 one DELTA from a coarse node",
    ),
    "tests/test_rate_spline_limits.py": (
        "Propagator numerics",
        "an R read outside the cumulative-rate spline of a callable gamma is "
        "refused at L0, L1 and L2, for a scalar and a matrix R, on both "
        "sides, with extreme values and rounding at each end accepted; a "
        "sweep and the CLI stopped before their first cost; a hand-built "
        "table refused at its build or first read; no refusal of an acausal "
        "pair, of order 0 of phi legs, of an unread t_final, of a constant "
        "rate or of an ExplicitR",
        "scipy quad of a nonlinear rate, sharing no code with the package",
        "1e-7 (spline, 301 nodes) / exact (unread t_final)",
    ),
    "tests/test_amputation.py": (
        "Symbolic engine",
        "open time and component slots, Dyson signs and bare-kernel requirements",
        "the amputated one-vertex response equals its input matrix entry by entry",
        "exact equality and explicit refusal",
    ),
    "tests/test_self_energy_targets.py": (
        "Multiplicities and canonical forms",
        "signed quartic weights through order four, nonlocal incidences and local mean insertions",
        "fixed integer kernel weights, WickIR round trip and streaming parity",
        "exact",
    ),
    "tests/test_quenched_spectral.py": (
        "Spectral propagators",
        "site-cubic variance coefficients through second order, finite-size slope and slow modes",
        "rotated two-component Itô hierarchies, scalar OU variance and the free-diffusion limit",
        "1e-11 absolute for the hierarchy and 2e-6 relative for the size slope",
    ),
    "tests/test_scalar_kernel_grid.py": (
        "Integrators",
        "two pinned times on an irregular grid for the response and noise channels",
        "separately implemented ordered GL integrals using the supplied amputated diagrams and weights",
        "5e-14 absolute and 3e-14 relative",
    ),
    "tests/test_self_energy_grid.py": (
        "Integrators",
        "local and nonlocal self-energies, dense components, finite history, delays and callback scratch; TCL response and covariance",
        "Hartree and sunset formulas, explicit shifted clocks and ordered versus scalar-grid results; Gaussian opacity and linear drift",
        "exact grid and zero checks, 1e-13 absolute and 2e-13 relative for third-order backend parity",
    ),
    "tests/test_spectral.py": (
        "Spectral propagators",
        "disorder-averaged R*, C* from a spectral density; averaging; "
        "delta-density reduction to OU",
        "OU closed form at a delta density; Marchenko-Pastur convergence",
        "1e-12 (delta) / recorded",
    ),
    "tests/test_tabulated_response.py": (
        "Integrators",
        "scalar tabulated response, causal and interpolation bounds, frozen data and two-process native caching",
        "analytic cubic in log time; direct build versus disk read and changed table data",
        "3e-14 relative for the analytic response; exact cache and mask checks",
    ),
    "tests/test_tabulated_covariance.py": (
        "Integrators",
        "tabulated equal-time covariance, component exchange and cross-process cache reuse",
        "Wiener covariance and finite-dimensional nodal factors; direct build versus disk read",
        "exact on dyadic times, nodal blocks and cache checks",
    ),
    "tests/test_tabulated_yaml.py": (
        "Integrators",
        "relative NPZ inputs, immutable run snapshots, and table destination and domain checks",
        "analytic scalar first-order moment and config input provenance",
        "1e-13 relative for the moment; exact file paths and validation checks",
    ),
    "tests/test_gauss_legendre_integrator.py": (
        "Integrators",
        "tensor-product Gauss-Legendre time integration on the causal simplex",
        "hand-derived quadrature; QMC",
        "1e-5",
    ),
    "tests/test_evaluate_pipeline.py": (
        "Integrators",
        "spatial analysis, causal orderings, integrand assembly",
        "specification",
        "exact",
    ),
    "tests/test_msr_numerics_regressions.py": (
        "Integrators",
        "causal lower bounds from external response legs, two-time "
        "observables, C-table diagonal ridge, reality projection, "
        "external_times through every backend",
        "closed forms; all five backends against each other",
        "1e-6 - 1e-10",
    ),
    "tests/test_dynamic_coupling.py": (
        "Integrators",
        "spacetime-dependent (callable) κ^(m) couplings, per-sample and "
        "vectorised contracts, propagator-indexed contraction",
        "static tensor at the same point; two contracts against each other",
        "1e-12",
    ),
    "tests/test_nonlocal_leg_order.py": (
        "Integrators",
        "leg order of a callable κ^(m): every coupling-sum term evaluated at "
        "its own legs, on each integration route and the order-2 FK channel",
        "numpy hand contraction; the old leg-order-blind value shown to " "differ",
        "1e-12",
    ),
    "tests/test_callable_vertex_copies.py": (
        "Integrators",
        "a callable non-local coupling at several sets of points (two copies "
        "of one vertex at order 2), and the leg structure of equal_time / "
        "already_R_contracted copies, which the coupling sum routes term by "
        "term",
        "numpy hand contraction of the order-2 six-point function (sum over "
        "the 10 partitions into triples); demo 4's Campbell closed form; the "
        "old per-instance measure shown to differ",
        "1e-12 / 1e-3 (QMC)",
    ),
    "tests/test_nquad_callable_coupling.py": (
        "Integrators",
        "callable (spacetime-dependent) couplings on adaptive quadrature, "
        "which used to refuse them: plain, equal_time and "
        "already_R_contracted vertices, both contracts, matrix R, and "
        "make_scipy_integrand",
        "gauss_legendre on the same diagrams; demo 4's closed form and exact "
        "moment hierarchy; numpy hand contraction",
        "1e-10 - 1e-12",
    ),
    "tests/test_local_callable_coupling.py": (
        "Workflow and YAML",
        "a callable local coupling at L1 and in YAML: the rank contract, the "
        "MSR factor, the argument shapes, and a drift F0 (1 + beta x) "
        "exp(-lambda t) at orders 1-2 with t_min = 0.5 on every integrator",
        "exact Itô moment hierarchy of a Markov embedding with a "
        "deterministic state u = exp(-lambda t)",
        "1e-12 (GL) / 1e-10 (nquad) / 1e-4 (QMC)",
    ),
    "tests/test_equal_time_nonlocal.py": (
        "Integrators",
        "equal_time non-local vertices (single time integral)",
        "explicit δ-function reduction",
        "1e-8",
    ),
    "tests/test_R_contracted_vertex.py": (
        "Integrators",
        "already_R_contracted non-local vertices across L0/L1/L2",
        "raw-κ³ evaluation of the same diagram",
        "1e-12",
    ),
    "tests/test_external_functionals.py": (
        "Integrators",
        "time weights with read-outs of external legs: Gauss-Legendre with breakpoints, "
        "supports and gl_error, nquad, scalar and vectorized QMC, n_gauss auto, chunked "
        "Gauss-Legendre and the three contraction backends; legs at fixed times, a response "
        "leg, callable couplings, order 4, exact zeros; refusal of unsupported integrators",
        "an independent moment hierarchy with one added state per leg "
        "(tests/_weighted_reference.py, built on examples/reference/ito_moments.py)",
        "1e-10 (GL; 1e-12 across a declared breakpoint) / 1e-9 (nquad) / QMC error below "
        "4e-5 to 2e-2 relative, value within 5 errors / n_gauss auto within its error, below "
        "2e-6; exact zeros",
    ),
    "tests/test_time_weights.py": (
        "Integrators",
        "the TimeWeight, Readout and ExternalFunctional types and their refusals; time weights "
        "without read-outs on Gauss-Legendre, nquad and QMC; the times a weight receives; "
        "workers, chunked callable couplings, contraction backends and budgets; node counts, "
        "zeros and the rounding budget of n_gauss auto",
        "the moment hierarchy of tests/_weighted_reference.py; integrate_over for a weight of "
        "one; an outer quadrature of separate evaluations for a delayed vertex",
        "1e-10 (GL) / 1e-9 (nquad) / QMC error below 2e-2 relative, value within 5 errors; "
        "exact equality with integrate_over for a weight of one; exact refusals",
    ),
    "tests/test_weight_cuts.py": (
        "Integrators",
        "breakpoints, supports and exact zeros of time weights: convergence across a declared "
        "breakpoint, cuts that differ by rounding, hundreds of breakpoints, delayed vertices, "
        "samples outside a support, exact zeros that evaluate nothing",
        "the moment hierarchy of tests/_weighted_reference.py; an outer quadrature of separate "
        "evaluations for delayed vertices",
        "1e-12 to 1e-9 (GL, nquad) / n_gauss auto within its error, below 2e-6 / QMC error "
        "below 2e-2 (1e-1 on the scalar path) relative, value within 5 errors; exact zeros "
        "and call counts",
    ),
    "tests/test_readouts.py": (
        "Integrators",
        "read-outs of external legs: unit read-outs, sums of component pairs, fixed legs, "
        "chunked couplings, workers, an embedded scalar field, zero, extreme and overflowing "
        "coefficients, result fields and refusals",
        "the same evaluation through component_pair, summed with math.fsum",
        "exact for unit read-outs and workers; 1e-12 relative for sums of component pairs "
        "and chunked couplings; 1e-14 for fixed legs, an embedded field and extreme "
        "coefficients; exact zeros",
    ),
    "tests/test_weighted_reference.py": (
        "Integrators",
        "the reference of the weighted-leg tests (tests/_weighted_reference.py)",
        "covariance equations solved with SciPy's DOP853, and the package's unweighted "
        "integration paths",
        "1e-11 relative",
    ),
    "tests/test_weighted_sweep.py": (
        "Workflow and YAML",
        "Expansion.sweep with functionals: a weight of one and unit read-outs against "
        "integrate_over and component tuples, parallel and reused sweeps, prepared "
        "coefficients, exact zeros at some grid points, checks before the grid",
        "the same sweep with integrate_over in place of a weight of one, or with component "
        "tuples in place of unit read-outs; the serial sweep; Expansion.evaluate at each grid "
        "point",
        "exact row equality",
    ),
    "tests/test_functionals_workflow.py": (
        "Workflow and YAML",
        "sweep.functionals in YAML: the run against the Python sweep, refusals with their "
        "codes and dotted paths, --override and the JSON schema, --dry-run, run records, the "
        "WickIR digest, MCP and serve",
        "the same sweep through the L1 API",
        "exact row equality; error codes and paths",
    ),
    "tests/test_demo2_kernels.py": (
        "Integrators",
        "demo2's hand-written R-contracted κ³ / κ⁴ kernels, the raw-vs-"
        "R-contracted route on a NON-constant kernel, the "
        "already_R_contracted contract, pinned FK and order-0 values, "
        "the single-site cumulant ladder",
        "cusp-aware adaptive quadrature and randomised-Sobol QMC of the "
        "raw leg integrals; the cumulant generating function",
        "2e-9 for resolved κ³ references; up to 2e-2 for κ⁴ QMC",
    ),
    "tests/test_demo2_budget_cache.py": (
        "Self-consistency",
        "refined demo2 channel caches recheck the requested grid and current "
        "accuracy target; incomplete or inaccurate rows cannot pass verification",
        "controlled sweep/reference values and damaged cache records",
        "exact",
    ),
    "tests/test_demo2_moment_reference.py": (
        "Integrators",
        "demo2 FFFK/FFK4 with exact C_eff, all component pairs and spatial separation; "
        "analytic κ³/κ⁴ short-time, permutation, resonant-rate and serialization limits",
        "independent polynomial Itô generator of replicated OU noise; "
        "Gaussian and single-site limits; constant-kernel factorization",
        "2e-7 for FFFK, 2e-12 for covariance",
    ),
    "tests/test_coincident_external_labels.py": (
        "Integrators",
        "external operators sharing a spatial label are refused at L1 "
        "and L0 rather than silently mis-counted",
        "the distinct-label spelling of the same observable",
        "exact",
    ),
    "tests/test_observable_label_collision.py": (
        "Integrators",
        "observable labels spelled like generated names (points y_0, y_1, "
        "...; indices i_0, i_1, ...) give the values of ordinary labels at "
        "orders 0 to 4, at L0 (both engines, symbolic and operator-level "
        "expressions), L1 and YAML; generator and cache-key unit checks",
        "the ordinary-label spelling of the same observable; the exact Itô "
        "moment hierarchy (examples/reference/ito_moments.py)",
        "1e-12; 1e-6 against the hierarchy",
    ),
    "tests/test_literal_component_labels.py": (
        "Integrators",
        "numeric literal component labels ('1' is component 0) read alike by "
        "coupling symbols, propagator legs and the Kronecker deltas of "
        "diag_C, diag_R, iso_C and iso_R, at L0 (both engines, every "
        "integrator, scalar and batched interpreters, compiled plans); "
        "literals outside 1..n_components refused, pinned or not, and an "
        "in-range literal yields to its pin",
        "exact Ornstein-Uhlenbeck covariance and response; Isserlis' "
        "theorem; the exact Itô moment hierarchy "
        "(examples/reference/ito_moments.py)",
        "1e-13; 1e-9 against the hierarchy",
    ),
    "tests/test_group_position_conflict.py": (
        "Integrators",
        "two points of ONE R-connected direction group at two positions "
        "are refused at every entry point (an external ψ leg, a local "
        "two-ψ vertex); the label-independence of the refusal, the "
        "separated φφ control on every integrator",
        "the two coincident-position configurations the arbitrary pick "
        "was choosing between",
        "1e-12",
    ),
    "tests/test_higher_cumulants.py": (
        "Integrators",
        "non-Gaussian driving at cumulant order m ≥ 4 (κ⁴, κ⁵)",
        "brute-force Wick counting; MSR prefactors",
        "exact / 1e-10",
    ),
    "tests/test_matrix_r_evaluation.py": (
        "Integrators",
        "matrix-valued R with callable couplings in the scalar loop",
        "qmc_vectorized where legal; closed-form 1-D integrals",
        "1e-6",
    ),
    "tests/test_r_cache_mismatch.py": (
        "Integrators",
        "R-propagator indices vs the cache's R type: two-index R with a "
        "scalar-R cache, index-free R with a matrix-R cache and a two-index "
        "absorbed R raise at every entry point; matching pairs on every "
        "backend, N = 1, and L1 flag overrides",
        "numpy hand contraction of the coupling (R = Θ is 1 on the domain)",
        "1e-12",
    ),
    "tests/test_matrix_r_batched.py": (
        "Integrators",
        "matrix-valued R (DiagonalA with distinct rates, a non-normal dense "
        "ExplicitR) on gauss_legendre, qmc_vectorized, "
        "integrate_two_point_qmc and the method='qmc' dispatch: static, "
        "callable, equal_time and already_R_contracted vertices, "
        "integrate_over, unequal external times; absorbed-R leg indices "
        "pinned to their partners'",
        "exact Itô moment hierarchy (Markov embedding; a constant random "
        "source for κ³), closed form Σ κ M M M, scipy expm + quad_vec hand "
        "contractions; the scalar loop on the same Sobol points; nquad",
        "1e-10 (vs exact) / 1e-12 (same points, GL vs nquad)",
    ),
    "tests/test_time_variable_recipe.py": (
        "Integrators",
        "the change of integration variable of the user guide: one system "
        "in t and the same system in u (t = u + 0.4 u², t_min = 0.3, two "
        "components, no index symmetry); C from κ² and white σ² with a "
        "time-dependent DiagonalA rate, cubic and quartic local vertices, "
        "raw, equal_time and already_R_contracted κ³, fixed and integrated "
        "externals; each rule with one factor of J wrong is detected; the "
        "Einstein-de Sitter lensing toy in λ and in χ",
        "the same quantity posed in the other variable (closed-form map "
        "and kernels)",
        "1e-10",
    ),
    "tests/test_vectorized_r_time.py": (
        "Integrators",
        "vectorised response callables: the four built-in DiagonalA R "
        "classes on arrays, R_time_batch / R_matrix_batch calling a "
        "vectorised R once per batch and any other R once per distinct "
        "causal pair, ExplicitR(vectorized=True), the YAML key "
        "R_time_vectorized and its load-time probe; pickling and two "
        "workers; 2-D and broadcast times; channel totals on every "
        "integrator with scalar and matrix R, constant and time-dependent "
        "rates, t_min != 0; static, equal_time and already_R_contracted "
        "κ³ with a matrix R",
        "the scalar calls of the same R (np.vectorize, the old path)",
        "0 (bitwise)",
    ),
    "tests/test_matrix_r_index_and_zero_dim.py": (
        "Integrators",
        "matrix-valued R component indices when two R propagators share one "
        "pair of points; the zero-dimensional dynamic-coupling branch under "
        "matrix R; its two-index absorbed-R variant is refused",
        "numpy hand contraction of the same diagram, with the old "
        "endpoint-lookup value shown to differ; diag_R=True at R = 1; "
        "closed form for the zero-dimensional diagrams; the four backends "
        "against each other",
        "1e-12",
    ),
    "tests/test_diag_fast_component_labels.py": (
        "Integrators",
        "observable component labels pinned through fixed_indices on a C "
        "propagator in the iso_R + diag_C scalar fast path; the Kronecker "
        "delta between C legs when il != ir",
        "numpy hand contraction over the full C matrices; all five backends "
        "against each other; the label-blind value shown to differ; "
        "independent two-state OU covariance",
        "1e-12 (backends) / 1e-3 (quadrature vs QMC) / 1e-4 (C table)",
    ),
    "tests/test_hormander_moments_reference.py": (
        "Integrators",
        "the vector-field (Hörmander-form) moment reference used by demo 5 "
        "part C (examples/reference/hormander_moments.py; no sft-wick code): "
        "Stratonovich and Itô moments of affine noise in one and two "
        "dimensions, the Itô branch against ito_moments, the tag expansion, "
        "two-time moments",
        "closed forms; the linear moment equations of the Itô form "
        "(solve_ivp); ito_moments.PolySDE",
        "1e-9 - 1e-13",
    ),
    "tests/test_multiplicative_noise_l1.py": (
        "Workflow and YAML",
        "multiplicative white noise at L1 (MultiplicativeImpulse): D = g gᵀ "
        "and the noise-induced drift, the vertices and their MSR factors, "
        "⟨φ_a⟩ and ⟨φ_a φ_b⟩ per bookkeeping tag at vertex orders 0-3 (Itô "
        "and Stratonovich, scalar and matrix R, two times), the YAML route, "
        "the one-site refusal",
        "exact moment hierarchy in Hörmander form (no noise-induced drift "
        "formed); finite differences of g",
        "1e-9 (GL) / 2e-3 (qmc_scalar)",
    ),
    "tests/test_ito_moments_reference.py": (
        "Integrators",
        "the exact Itô moment-hierarchy reference used by demos 4 and 5 "
        "(examples/reference/ito_moments.py; no sft-wick code): OU "
        "variance, quadratic- and cubic-drift corrections, shot-noise "
        "cumulants, multiplicative noise, a non-normal linear system",
        "closed forms; Campbell's theorem; Lyapunov equation",
        "1e-13",
    ),
    "tests/test_validation_imports.py": (
        "Integrators",
        "the oracle in validation/ and the two reference engines import "
        "only the standard library, numpy, scipy, yaml, hypothesis, psutil "
        "and each other, and never the package side (an AST walk with relative and "
        "absolute names resolved, over every file but validation/lower.py, "
        "lower_v042.py and worker.py), nor lowering_parts.py, the closed "
        "form of C the lowerings share; running the oracle on every demo and "
        "on a model with every noise block loads no sft_wick module",
        "the import statements; sys.modules of a fresh interpreter",
        "exact",
    ),
    "tests/test_validation_fuzz.py": (
        "Integrators",
        "the random cases of the fuzzer (validation/draw.py), the fuzzer "
        "(validation/fuzz.py) and the shrinker (validation/shrink.py): "
        "twenty seeds covering every drawn feature, each case pinned by a "
        "digest and the oracle's largest non-trivial value pinned, with the "
        "package within the declared Gauss-Legendre tolerance of the "
        "oracle; the admissible flags held in the closed-form C on 300 "
        "draws and each condition of isotropy needed; one case with its "
        "flags on through the worker subprocess on three integrators; a "
        "planted fault in the cubic drift found in exactly the cases that "
        "have one and shrunk to the source and cubic drift; the verdict of "
        "every worker status, origin and stage; the summary's counts; the "
        "watchdog against a job stuck in compiled code, and a crashed "
        "worker with its return code; "
        "a worker past its memory limit killed, an oracle past its limit "
        "stopped in the main thread and only measured in another, both "
        "limits reaching the records through a run, a case started only when "
        "every running case and the new one fit under their limits with the "
        "reserve left, a run that waits for the reserve and ends once every "
        "case has run, a run stopped by SIGTERM or SIGKILL that leaves no "
        "process running, a process told a parent it no longer has that "
        "ends at once, and a pool process that dies replaced, with the case "
        "that killed it recorded and the case started beside it run again "
        "alone and passing; the shrinker under the run's two limits",
        "the oracle (validation/hierarchy.py); the closed-form C",
        "1e-12 (pinned oracle values); 1e-13 (isotropic C); the declared "
        "tolerances",
    ),
    "tests/test_validation_draw.py": (
        "Integrators",
        "properties of the fuzzer's sampler (validation/draw.py) over 300 "
        "seeds per property chosen by hypothesis, derandomized: a "
        "seed gives one case, which survives the JSON round trip, and a "
        "forced kind is kept; the flags agree with the model and its kind, "
        "and Poisson noise is drawn as the sampler's rules say; "
        "the observable is one the oracle and the package both take; the "
        "largest weight and the tags up to it",
        "the sampler's own rules; the binomial count of tags",
        "exact",
    ),
    "tests/test_validation_hierarchy.py": (
        "Integrators",
        "the oracle's ModelSpec compiler (validation/hierarchy.py; no "
        "sft-wick code) on what no demo exercises: OU blocks loaded onto "
        "both components, shared white noise, two positions, two-time and "
        "integrated legs, t_min != 0; a constant source, static cumulants "
        "of orders 1-3 and a white cumulant with no index symmetry, the "
        "joint cumulant; multiplicative noise at two positions; two "
        "independent initial-law families; the spatial kernels in 2-D and "
        "3-D and the Gaussian overlap of Poisson pulses in 1-D and 2-D; the "
        "termination guard, JSON round trip, refusals",
        "Lyapunov equation by scipy.linalg.expm; closed forms; exact "
        "identities (shared noise, a deterministic shift); scipy quad and "
        "dblquad",
        "1e-12 (1e-13 for the mean, 1e-14 for the kernels, 1e-10 for the "
        "overlap)",
    ),
    "tests/test_validation_lower.py": (
        "Integrators",
        "the lowering of a ModelSpec onto sft-wick (validation/lower.py, "
        "the closed form of C in validation/lowering_parts.py): "
        "the closed-form integrals of C against mpmath at resonant, "
        "negative and large rates; each method of the triangle integral "
        "and of its moments against the others at every switch between "
        "them; C before t_min; the closed-form C against the oracle's free "
        "two-time function and against the noise callables integrated by "
        "quadrature; package against oracle channel by channel for the "
        "source, F, G, static and white cumulants, white and exponential "
        "Poisson pulses, Stratonovich multiplicative noise beside white "
        "noise, loaded OU blocks in 3-D, one component, diagonal blocks "
        "under the default diag_C, two times, integrated legs and the joint "
        "cumulant at the scale of its cancellation, pinned by hand; the C "
        "routes; orders, refused legs and refused noise; QMC errors added in "
        "quadrature; the comparison rules, the declared tolerances and "
        "negative controls for raw moments and joint cumulants",
        "mpmath; scipy quad and dblquad; the oracle "
        "(validation/hierarchy.py)",
        "1e-13 (integrals), 1e-14 (moments); 1e-12 (closed-form C against "
        "the oracle), 1e-9 (against quadrature); the declared tolerances",
    ),
    "tests/test_validation_demo_package.py": (
        "Integrators",
        "the package values committed for demos 4, 5 and 7, rebuilt from a "
        "ModelSpec through validation/lower.py: the 1,497 values whose "
        "route the lowering shares are counted, and up to five "
        "deterministic evaluations per demo part and integrator are rerun, "
        "covering every tag of demo 4's case table and a two-time case "
        "with distinct components",
        "the demos' results files; the oracle",
        "1e-12 relative; stored zeros to 1e-15; the declared tolerance "
        "against the oracle",
    ),
    "tests/test_validation_lower_v042.py": (
        "Integrators",
        "the lowering onto sft-wick 0.4.2 (validation/lower_v042.py) run on "
        "the current release, which has none of the 0.4.2 bugs: the pinned "
        "fuzz seeds that 0.4.2 can express, and three more, agree with the "
        "oracle channel by channel and together cover every feature 0.4.2 "
        "can express in the first 300 draws; multiplicative noise and the "
        "connected target are refused; the module imports nothing of the "
        "current lowering or the worker",
        "the oracle (validation/hierarchy.py); the import statements",
        "the declared Gauss-Legendre tolerance",
    ),
    "tests/test_validation_worker.py": (
        "Integrators",
        "the worker that runs a lowering in its own process "
        "(validation/worker.py): one stream with jobs that differ only in C "
        "source, flags, orders and weight, lines that are not JSON, not "
        "UTF-8 or nested too deeply, malformed timeouts, refusals by the "
        "lowering and by the package, a package from the wrong directory and "
        "a job past its deadline, with stdout carrying only results; a "
        "lowering that prints to sys.stdout and file descriptor 1; the "
        "deadline against an except Exception; the bounded cache; the "
        "version read from a source tree and from unpacked wheels; an error "
        "in an oracle callable that the package called reported as a "
        "callback",
        "the lowering run in the test process; pyproject.toml",
        "1e-14 relative",
    ),
    "tests/test_validation_demos.py": (
        "Integrators",
        "every hierarchy value committed for demos 4, 5 (parts A and C) "
        "and 7 (items a-e), 1,772 values, rebuilt from a ModelSpec with "
        "the oracle's own state layout and channel tags; demo 4 level A at "
        "F = 0 and its four-point joint cumulant",
        "the demos' results files; Campbell's theorem "
        "(examples/demo4/poisson_noise.py)",
        "1e-12 relative; stored zeros to 1e-15",
    ),
    "tests/test_treewidth.py": (
        "Propagator numerics",
        "joint conditional cuts on a causal triangle, separator interpolation, "
        "mixed-component cubic loop with unequal external times, memory and callback guards",
        "ordered-simplex polynomial integral and independent kink-split Gauss-Legendre",
        "1e-14 / 1e-11",
    ),
    "tests/test_gl_white_noise_kinks.py": (
        "Integrators",
        "Gauss-Legendre splits the domain at kinks: unordered ends of a "
        "white-noise C, unordered parents of a multi-psi vertex; the "
        "orientations are the consistent total orders; a closed-form C is "
        "split on its own declaration or a numerical probe, never on the "
        "model it replaces",
        "linear extensions of the causal order; the exact Itô moment " "hierarchy",
        "exact / 1e-11",
    ),
    "tests/test_kink_split_nquad_couplings.py": (
        "Integrators",
        "nquad splits the time domain at kinks as Gauss-Legendre does "
        "(white-noise C, matrix R); a coupling callable declaring "
        "has_coincident_time_kinks contributes its leg times (raw vertex) "
        "or partner times (already_R_contracted), read through the MSR "
        "wrapper; equal_time vertices contribute none",
        "exact Itô moment hierarchy; the pairs by construction",
        "exact / 1e-12",
    ),
    "tests/test_certified_moments.py": (
        "Integrators",
        "exact and bounded GL intervals on the same OU diagram and its WickIR; "
        "Campbell intervals at distinct and coincident rates",
        "finite-start white-noise mean and direct high-precision Campbell integral",
        "outward interval containment",
    ),
    "tests/test_exact_ou_integrator.py": (
        "Integrators",
        "ordered exponential integrals, finite-start cancellation in the OU mean, "
        "the stationary scalar mean, and covariance eligibility",
        "analytic ordered exponentials and the stationary OU mean; GL with direct covariance",
        "1e-13 relative; explicit refusal",
    ),
    "tests/test_kink_split_external_time.py": (
        "Integrators",
        "a kink between an integration time and an external point pinned "
        "at a fixed time is cut, not paired: the variable's range is cut "
        "at that time, the cut is carried to the variables ordered "
        "against it and to the parents whose min() bound it enters, and "
        "no cut is made when every external sits at one time; an external "
        "swept by integrate_over pairs like an integration variable "
        "instead, and two swept ones pair too, unless the full causal "
        "closure (a chain through a fixed external included) orders them; "
        "a swept external below a carried lower cut is cut; the pairs, the "
        "cuts and the values do not depend on PYTHONHASHSEED",
        "exact Itô moment hierarchy, transported over the lags between "
        "the external times; runs under eight hash seeds, bit for bit",
        "exact / 1e-11",
    ),
    "tests/test_demo4_asymmetric_noise.py": (
        "Integrators",
        "demo 4: compound-Poisson noise asymmetric in points and in "
        "components; level A 3- and 4-point functions for every component "
        "tuple (raw on Gauss-Legendre split at declared kinks, "
        "R-contracted, unequal times); level B channels FK3, FF, FFK4 of "
        "<phi_a phi_b>",
        "direct quadrature; Campbell closed form; exact Itô moment " "hierarchy",
        "1e-12 (levels A and B) / 1e-3 (raw QMC)",
    ),
    "tests/test_demo5_white_noise.py": (
        "Integrators",
        "demo 5: white noise (ConstantImpulse matrix) with coloured noise, "
        "t_min = 0.5, the diag_C=False, diag_C=True and iso_C=True paths, "
        "orders 0-4 and 1-, 2-, 3-point functions on every integrator; "
        "multiplicative noise at L0 with two-psi vertices, scalar and "
        "matrix R",
        "exact Itô moment hierarchy (Markov embedding of the coloured " "noise)",
        "1e-10 (GL, nquad) / 1e-12 (nquad, order 2) / "
        "1e-3 - 1e-4 (QMC) / 1e-8 (order 4)",
    ),
    "tests/test_demo6_static_vertices.py": (
        "Integrators",
        "demo 6: two copies of one non-local vertex (the order-2 six-point "
        "function, static and equal_time), static cumulants with F (channels "
        "F X3, F F X4), and an m = 2 vertex, whose order-1 contribution is "
        "the C of that noise",
        "closed form (sum over the ten splits; C of the same noise); exact "
        "Itô moment hierarchy at several observation times",
        "1e-12 / 1e-10",
    ),
    "tests/test_demo6_cubic_quartic.py": (
        "Integrators",
        "demo 6: a quartic (psi phi phi phi) and a cubic local vertex in one "
        "system, orders 2-3 of <phi_a> and <phi_a phi_b>, channel by channel",
        "exact Itô moment hierarchy with a cubic drift term",
        "1e-10 / 1e-8",
    ),
    "tests/test_demo6_high_cumulants.py": (
        "Integrators",
        "demo 6: m = 4 and m = 5 non-local vertices on every route "
        "(R-contracted callable, raw callable, static, static equal_time), "
        "at equal and distinct external times, matrix R on nquad",
        "Campbell's theorem for compound-Poisson noise; the static closed "
        "form; both demos' Itô moment hierarchies",
        "1e-12 / 1e-2 (raw QMC)",
    ),
    "tests/test_demo4_order4_channel.py": (
        "Integrators",
        "demo 4 at order 4: the F^3 kappa^3 channel of <phi_a phi_b> (30 "
        "diagrams), white and exponential pulses",
        "exact Itô moment hierarchy at tag F^3 mu^1",
        "1e-9 / 1e-6",
    ),
    "tests/test_demo7_space.py": (
        "Integrators",
        "demo 7: the two-time <phi_a(x,t) phi_b(y,t')> at orders 0-2 on every "
        "integrator (external_times, both time orders, matrix R, a mixing "
        "white noise); a four-coefficient Legendre angular kernel at three "
        "angles; the quadrature tables of a custom and a general kappa2; "
        "integrate_over and the three-point function at order 2",
        "the exact Ito moment hierarchy of the Markov embedding at the "
        "observation points, whose two-time propagation and integrated fields "
        "are themselves checked against quadrature",
        "1e-12 - 1e-6 (GL, nquad) / 1e-4 - 1e-2 (QMC, coarse tables)",
    ),
    "tests/test_demo7_shot3d.py": (
        "Integrators",
        "demo 7: 3-D positions with a callable kappa3 (compound-Poisson shot "
        "noise in R^3) at orders 0-2, off-diagonal component pairs, raw "
        "equal-time and R-contracted vertices, scalar and matrix R",
        "Gaussian overlap integrals against coordinate-by-coordinate "
        "quadrature; the exact Ito moment hierarchy at the three points",
        "1e-10 (GL) / 3e-3 (QMC)",
    ),
    "tests/test_qmc_sobol_bits.py": (
        "Integrators",
        "the Sobol samplers pass bits=64: scipy's default 30-bit points "
        "bias every QMC mean by -(f(1) - f(0))/2^31, the same for every "
        "seed and sample count, and an AST guard keeps a new call site "
        "from inheriting the default",
        "the closed-form bias of exp(2u) on [0, 1] (scipy only); demo 7's "
        "two-time channel against its exact moment hierarchy",
        "1e-2 (the formula) / 1e-11 (the channel)",
    ),
    "tests/test_demo8_reference.py": (
        "Integrators",
        "demo 8's reference: the moment hierarchy with a time-dependent "
        "generator, the free C by quadrature of its definition, the erf C of "
        "a Gaussian temporal kernel, and the hand-contracted orders 1 and 2",
        "ito_moments (expm_multiply) where the coefficients are constant; the "
        "two-time hierarchy of every embedding; dblquad; the hierarchy for a "
        "kernel that has one",
        "1e-10 - 1e-11",
    ),
    "tests/test_demo8_time_dependent_rate.py": (
        "Integrators",
        "demo 8 (a): a callable DiagonalA rate, unequal and time-varying (so "
        "a matrix R), t_min below and above 0, orders 0-2 of 1-, 2- and "
        "3-point functions; the rate-cache spacing; the package's C table",
        "exact Itô moment hierarchy with a time-dependent generator "
        "(solve_ivp, rtol 1e-12)",
        "1e-10 (GL) / 1e-7 (nquad) / 1e-4 (table)",
    ),
    "tests/test_demo8_oscillator.py": (
        "Integrators",
        "demo 8 (b): ExplicitR with a damped-oscillator response that changes "
        "sign, quadratic and cubic local vertices, white force, channels at "
        "orders 0-2 and at unequal external times",
        "exact Itô moment hierarchy of the (x, v) embedding, conditioned at "
        "the earlier time for the two-time rows",
        "1e-8 (GL) / 1e-7 (QMC) / 1e-4 (table)",
    ),
    "tests/test_demo8_kernels.py": (
        "Integrators",
        "demo 8 (c): Matérn-3/2 and damped-cosine CustomKernels inside "
        "interacting diagrams, and GaussianTemporal, which has no finite "
        "embedding",
        "moment hierarchy of each kernel's 2-D linear-SDE embedding; "
        "hand-contracted diagrams with C in closed form (erf); "
        "time-translation invariance",
        "1e-10 / 1e-3 (table)",
    ),
    "tests/test_demo8_white_noise_table.py": (
        "Integrators",
        "demo 8 (d): a white-noise amplitude varying in time "
        "(CustomImpulse), orders 0-2, and how the spline-table C converges in "
        "its step where white noise kinks C",
        "exact Itô moment hierarchy with a time-dependent diffusion; the "
        "quadrature C at the same points",
        "1e-10 (exact C) / 2e-3 (table)",
    ),
    "tests/test_iso_c_value.py": (
        "Integrators",
        "an index-free (iso_C=True) C propagator stands for c of "
        "C_ab = δ_ab c, not the trace N c: orders 0-2 at N = 2 on four "
        "backends; a non-isotropic C is refused",
        "the iso_C=False expansion of the same system",
        "1e-10",
    ),
    "tests/test_initial_state.py": (
        "Workflow and YAML",
        "fixed-time, equal-time and continuous driving cumulants, including "
        "nonlinear propagation and the initial endpoint",
        "matrix exponentials, direct averaging over two initial values "
        "and compensated Poisson increments",
        "1e-15 to 1e-12",
    ),
    "tests/test_mean_observables.py": (
        "Workflow and YAML",
        "deterministic external factors for raw and connected moments and integrated times",
        "closed form for deterministic linear response with a tagged source",
        "1e-15",
    ),
    "tests/test_grouped_vertices.py": (
        "Symbolic engine",
        "ordered field slots, grouped coordinates, shifted clocks and equal-time response zeros",
        "explicit index assignments and independent pairing certificates",
        "exact",
    ),
    "tests/test_shifted_times.py": (
        "Integrators",
        "fixed delays with causal cuts, unequal and integrated external times",
        "retarded OU integrals and Gaussian pairings",
        "method dependent",
    ),
    "tests/test_grouped_workflow.py": (
        "Workflow and YAML",
        "grouped drift, asymmetric rate tensors, time-only spatial kernels and YAML input",
        "bare tensor, MSR phase and closed unequal-time integral",
        "1e-12",
    ),
    "tests/test_grouped_ir.py": (
        "Symbolic engine",
        "transport of grouped coordinates, directed lags and time deltas",
        "lossless reconstruction, dummy relabelling and changed group/lag witnesses",
        "exact",
    ),
    "tests/test_campbell.py": (
        "Workflow and YAML",
        "joint compound-Poisson characteristics, compensation and quadratic insertions",
        "direct mark laws, atom probabilities and independent Poisson expectations",
        "readout-specific floating-point tolerances",
    ),
    "tests/test_random_coupling.py": (
        "Workflow and YAML",
        "Gaussian disorder, grouped response times and shared disorder across noise copies",
        "Isserlis matrix-entry averages and conditional moment coefficients",
        "1e-10 absolute for finite-time matrix coefficients",
    ),
    "tests/test_network_components.py": (
        "Workflow and YAML",
        "directed and undirected network response, covariance and node-local drift",
        "matrix Ornstein–Uhlenbeck integrals and tagged Itô moment equations",
        "readout-specific floating-point tolerances",
    ),
    "tests/test_linear_hawkes.py": (
        "Workflow and YAML",
        "marked count increments in overlapping or separated windows, plus jump tensor conventions",
        "independent Poisson-cluster branching and analytic Poisson increments",
        "1e-10 absolute for finite-window cumulants",
    ),
    "tests/test_markov_embedding.py": (
        "Workflow and YAML",
        "finite colored forcing, scalar and matrix random rates, Prony memory and Erlang delay",
        "independent polynomial moments, conditional Gaussian integration and matrix ODEs",
        "1e-10",
    ),
    "tests/test_kramers_moyal_vertices.py": (
        "Workflow and YAML",
        "third and fourth Itô generator terms with polynomial coefficients",
        "unequal-time OU response integrated independently, with a factorial witness",
        "1e-14",
    ),
    "tests/test_system_t_min.py": (
        "Workflow and YAML",
        "System.t_min reaches the integrators through Expansion.evaluate "
        "and sweep; a cache built for another t_min is refused",
        "time-translation invariance (stationary noise, constant drift)",
        "1e-10",
    ),
    "tests/test_l1_structure_guards.py": (
        "Workflow and YAML",
        "callable-γ scalar/matrix R decided on the whole spline grid; the "
        "Γ spline reaches a negative t_min; t_max beyond t_max_cache "
        "refused; diag_R / diag_C refused when R or C has off-diagonal "
        "entries (dense R, mixing κ² or σ², a mixing κ² that raises at "
        "some probe points, a mixing κ² or σ² of vector positions read at "
        "the positions of evaluate and sweep), diagonal structures accepted",
        "scipy quad of the rate; Lyapunov equation of the Markov embedding; "
        "scipy dblquad of R κ² R",
        "1e-5 (spline) / 1e-10 / 1e-9",
    ),
    "tests/test_demo3_shot_noise.py": (
        "Propagator numerics",
        "demo 3 filtered-Poisson cumulants, the R-contracted kernel K_R, and "
        "the t_tilde branch dispatch",
        "Campbell's theorem vs Monte Carlo of the event process; m-dimensional "
        "quadrature of the raw leg integral; the package's own ClosedFormC; "
        "60-digit mpmath at the branch boundary",
        "exact / 1e-10",
    ),
    "tests/test_demo3_levels.py": (
        "Workflow and YAML",
        "demo 3 level A: the free-field m-point function through the package, "
        "and the R-contracted vertex against the raw one",
        "closed form (level A is a single diagram, hence exact); QMC on the "
        "raw-vertex path",
        "exact / 2e-4",
    ),
    "tests/test_variational_perturbation.py": (
        "Workflow and YAML",
        "scalar and asymmetric matrix delta coefficients, compensating drift, "
        "real stationary point selection, functional order-one FAC, "
        "dynamic-rate cache reuse and process-parallel evaluation",
        "tagged Itô moment generator, damping derivative, finite-volume "
        "Fokker–Planck and scalar Hartree ODE",
        "1e-8 coefficients, 1e-7 derivative, 1% FP, 1e-10 Hartree",
    ),
    "tests/test_workflow.py": (
        "Workflow and YAML",
        "System / Expansion / Propagators / SweepResult surface; end-to-end "
        "vs the raw API; two-time sweeps; ordered, selective and batched diagrams; "
        "signed drift, noise and initial conditions in the system description",
        "raw L0 pipeline (validate_phase5); closed forms; full expansion and causal response pairings",
        "1e-6 for numerical values; exact diagram order and counts",
    ),
    "tests/test_sweep_component_tuples.py": (
        "Workflow and YAML",
        "n-point sweeps: Expansion.sweep, the YAML sweep block and the CLI "
        "over component tuples of the observable's length; demo 4 level A "
        "from two shipped configs; the refusals (tuple length, index range, "
        "a repeated tuple or grid value, colliding columns)",
        "the Campbell closed form K_R of examples/demo4; a numpy einsum for "
        "a static kappa^3 under component-dependent rates; "
        "Expansion.evaluate at the same point",
        "exact (sweep vs evaluate) / 1e-12 / 5e-3 (QMC)",
    ),
    "tests/test_ambiguous_user_names.py": (
        "Workflow and YAML",
        "names read in two ways: two operators sharing a component letter "
        "given two indices (L1, YAML), two vertices with one name, vertex "
        "names whose labels coincide for two sets, positions keys that name "
        "vertex points (L1, L0); the legal spellings keep their values",
        "a brute-force enumeration of the subsets of 1585 name sets; the "
        "distinct-letter spelling and the positions without the stray key",
        "exact; 1e-12",
    ),
    "tests/test_observable_operator_inputs.py": (
        "Workflow and YAML",
        "FieldOperator observables in System.expand (order 0 at distinct "
        "times, the FK channel at order 2, the same expansion as the string "
        "spelling, one index per shared letter); literal labels and foreign "
        "fields refused; set and frozenset observables refused, a dict's "
        "keys view accepted in its insertion order, the keys view of another "
        "mapping (a ChainMap's included) refused; a physical field named "
        "psi refused; each record draws for operators the caller built or "
        "cached, each edge joins the operators of its pair, a drawing reads "
        "no uid, and no call moves the uids back",
        "closed-form inner and scipy quad outer integral of the exponential "
        "covariance; the FK channel of a constant kappa^3 as a 1-D quad",
        "1e-12; 1e-9; bit equality between spellings",
    ),
    "tests/test_spec_wrapper_aliasing.py": (
        "Workflow and YAML",
        "a callable DiagonalA rate that fills and returns one buffer, in the "
        "spline grid, R, the order-0 and order-2 totals at L1 and iso_R "
        "through YAML gamma_module; SeparableTranslation and "
        "SeparableRotation kernels that share one output buffer, in kappa2 "
        "and the order-0 and order-2 totals on the lazy and full tables, "
        "gauss_legendre and dblquad; the YAML R_time_vectorized probe with "
        "an R that fills one buffer or uses its time arrays as scratch space",
        "closed-form Gamma of the rates; nested scipy quad of the order-0 C; "
        "the same callables without the buffer or the write",
        "1e-8 (R and the rate system's C); 1e-10 (separable C); bit equality "
        "against the fresh callables",
    ),
    "tests/test_empty_order_selection.py": (
        "Workflow and YAML",
        "an order at which the expansion holds no diagram (order 1 of a "
        "cubic F) as zero rows of a moment-target sweep, alone, beside other "
        "orders, with a channel selection, with reused integrands, in "
        "evaluate's by_order, and through --override sweep.orders=N",
        "closed-form covariance of test_observable_operator_inputs",
        "1e-12; exact zeros",
    ),
    "tests/test_user_hook_arguments.py": (
        "Spectral propagators",
        "user hooks that write into their arguments or fill and return them: "
        "the density callable of SpectralDensity.from_callable and the f of "
        "average, at L0 and at L1 order 0, and the refusal of a density "
        "callable that reorders its argument; read-only nodes and weights "
        "across pickle, joblib and copy; a solve_self_consistency distance "
        "and callback that write into the state, at damping 0 and 0.35, on "
        "array and dict states, and an initial state that is the step's own "
        "output buffer; a build_R_contracted_callable raw kernel that writes "
        "its positions, directly and at L1 order 1 on gauss_legendre and "
        "qmc_vectorized, and a chi grid the caller edits after the build",
        "scipy quad over the continuous density; the closed-form fixed point "
        "(I - A)^-1 b; the leg-factorised trapezoid sum; the same hook "
        "without the write",
        "1e-12; exact",
    ),
    "tests/test_sweep_selectors.py": (
        "Workflow and YAML",
        "the sweep's diagram selectors: a string vertex_types is one label "
        "and an integer orders one order, at L1, in System.expand, in YAML, "
        "through the CLI override and in the dry-run estimate; vertex_types "
        "as any iterable of strings; absent labels and orders, negative "
        "orders, empty selections and other types refused before any "
        "integral, except a "
        "label the connected target holds as a zero; every observable "
        "point required in positions_grid; integrate_over checked at load; "
        "tuple and NumPy overrides of list fields; YAML blocks of the wrong "
        "shape refused with their names",
        "the FK channel of a constant kappa^3 as a 1-D scipy quad integral",
        "1e-9",
    ),
    "tests/test_yaml_spec_coverage.py": (
        "Workflow and YAML",
        "the L1 specs YAML could not express: custom temporal / spatial / "
        "angular kernels, a matrix-valued explicit R, a matrix "
        "ConstantImpulse; validation of the vertex, kernel and sigma2 "
        "blocks; a misspelt key refused in every block; overrides into "
        "list entries; flags read from true/false words; a key written "
        "twice; spatial grid keys the run ignores; output requirements at "
        "load; isotropy flags refused when their condition fails; "
        "observable entries and point names checked before the run",
        "the equivalent L1 System; scipy quadrature of the defining C "
        "integrals; demo 3's Campbell closed form",
        "exact (YAML vs L1) / 1e-9 - 1e-6",
    ),
    "tests/test_yaml_alias_expansion.py": (
        "Workflow and YAML",
        "alias diamonds at keys nothing reads, shared tensors, depths from the "
        "limit to 300, both sides of the value and nesting limits, shipped "
        "configs, validate, --print-resolved, run and compare-resources",
        "recursive walk of the tree on 3000 random shared values; PyYAML reading "
        "of the same text",
        "the count equals the walk; refused within 2 s, one line, a dotted path",
    ),
    "tests/test_workflow_schema.py": (
        "Workflow and YAML",
        "the workflow JSON Schema: a valid 2020-12 document; keys, defaults "
        "and required keys of each block against its config dataclass; the "
        "keys of every block and type variant against the parser in both "
        "directions; value enumerations; every shipped config validates; "
        "every pair of keys one edit apart listed with what refuses it",
        "config dataclass field sets; the parser's own key check and value "
        "checks; the jsonschema reference validator",
        "exact",
    ),
    "tests/test_workflow_corpora.py": (
        "Workflow and YAML",
        "every single-edit misspelling (deletion, transposition, "
        "substitution) of every key in every shipped config refused with "
        "its dotted path and the key meant (substitutions outside the quick "
        "start marked slow); every misspelling that gives another key of "
        "the block refused as well; every key a shipped config leaves out, "
        "set by override, gives the result of writing it into the file; an "
        "override through a YAML alias or a merged mapping changes only the "
        "path it names and adds at most one container per step of the path; "
        "a file where an alias makes a value hold itself refused with the "
        "path of that alias; a node shared without a cycle accepted; at every "
        "key, a value that expands through shared nodes gives a short message "
        "and is never written out whole",
        "the parsed WorkflowConfig of the edited file, written out field by "
        "field; the jsonschema reference validator",
        "exact",
    ),
    "tests/test_workflow_cli.py": (
        "Workflow and YAML",
        "sft-wick config errors: exit status 2 and one stderr line with code, "
        "dotted path and suggestion, malformed observables included; a line "
        "with a code and a reason for a file YAML cannot read; "
        "validate, schema and --print-resolved; "
        "overrides of keys the file leaves out; rejection of unknown keys even with legacy settings; the "
        "ConfigError / OverrideError types; inline and trusted Python run records, "
        "stale module caches, tampered inputs and results, coordinate preservation, "
        "legacy replay and isolated reference checks",
        "the parsed config; an edited copy of the file; a real subprocess "
        "for the exit status; an independent moment hierarchy and analytic formulas",
        "exact for validation and replay; 1e-14 absolute for the analytic checks",
    ),
    "tests/test_workflow_serve.py": (
        "Workflow and YAML",
        "local JSON-RPC framing and peer credentials; owner-only socket paths; "
        "RunRecord parity with changed couplings and rates; external hooks refused",
        "a workflow executed through the CLI; credentials reported by the kernel",
        "exact",
    ),
    "tests/test_workflow_mcp.py": (
        "Workflow and YAML",
        "optional stdio tools, RunRecord shape and status, module hook rejection, "
        "Linux socket refusal across threads and child processes",
        "real MCP client, native workflow, an analytic linear moment and kernel errors",
        "exact for records and requests; Monte Carlo tolerance for simulation",
    ),
    "tests/test_validate_run_parity.py": (
        "Workflow and YAML",
        "sft-wick validate reports what run refuses, in one line with status "
        "2 before any stage: diag_R and diag_C, empty and repeated axes, "
        "pinned and integrated points, joined points at two positions, plot "
        "columns, output paths, the closed-form C module and flags; the "
        "shapes at every position on each axis; high-point observables "
        "validate with one pairing per R assignment; the "
        "neighbour of each refusal runs; what only the diagrams decide stops "
        "the run after the expansion",
        "the refusal of the integrators, compared directly over observables, "
        "targets, integrators and table kinds; a run with the closed form "
        "passed on",
        "exact",
    ),
    "tests/test_yaml_merge_limit.py": (
        "Workflow and YAML",
        "a file whose merges would stall PyYAML is refused before PyYAML "
        "lists them, in each shape of growth, with the dotted path of the "
        "merge key; both sides of the limit; the count matches the lists "
        "PyYAML builds on hand-written and random files, cycles included",
        "the lists PyYAML builds; yaml.safe_load at the limit",
        "exact",
    ),
    "tests/test_config_module_env.py": (
        "Workflow and YAML",
        "a module a config names leaves the environment as it was, a later "
        "process reads the standard library rather than a file beside the "
        "config, and a loky worker still imports what the module imports",
        "the standard library's own file; a new interpreter for each worker "
        "pool",
        "exact",
    ),
    "tests/test_config_error_paths.py": (
        "Workflow and YAML",
        "every refusal of the parser is a ConfigError with a code and a "
        "dotted path: module files Python cannot import, .npy files numpy "
        "cannot read, values the run cannot read; the exception type a "
        "caller caught before is kept; a message shows a value at a bounded "
        "size; a value that holds itself; a census of 39 wrong values on "
        "every key of two shipped configs; a tensor key whose aliases expand "
        "past the limit refused before NumPy reads it, at both sides of the "
        "limit",
        "the dotted path of the changed key; the census of the commit before",
        "exact",
    ),
    "tests/test_workflow_config.py": (
        "Workflow and YAML",
        "YAML → System lowering, run_workflow, overrides, dt, parallel "
        "layers, closed-form-only path, explicit R, callable modules and "
        "by-value hook transport to an existing worker pool",
        "L1 flow on the same physics; isolated hook unavailable to workers",
        "1e-6 / 2e-2 (spline vs exact C); exact (hook transport)",
    ),
    "tests/test_selfconsistency.py": (
        "Self-consistency",
        "solve_self_consistency: convergence, divergence, oscillation, "
        "max_iter reporting, mixing, state containers",
        "analytic fixed points; contrived failure modes",
        "tol as configured",
    ),
    "tests/test_drawing_style.py": (
        "Drawing and LaTeX",
        "matplotlib renderer, styles, labels and layout, including visible self-loops with automatic or pinned positions",
        "specification",
        "exact",
    ),
    "tests/test_lazy_drawing_import.py": (
        "Drawing and LaTeX",
        "fresh-process deferred exports, import discovery and ordering, "
        "reload, concurrent lookup, original pickle behavior, backend and "
        "failed-import retry",
        "public import contracts; pre-change renderer serialization",
        "exact",
    ),
    "tests/test_drawing_tikz.py": (
        "Drawing and LaTeX",
        "TikZ backend output structure and styles",
        "specification",
        "exact",
    ),
    "tests/test_repo_hygiene.py": (
        "Workflow and YAML",
        "tracked files hold no agent working files, development records, "
        "local absolute paths or task IDs; file names and commit messages "
        "hold no task IDs; evaluate.py respects its line ceiling and the extracted "
        "helpers are checked for imports back to it. Core imports, cold-start extension isolation, "
        "the isolated Wick/IR/GL/OU kernel computes analytic moments within its 12k-line budget and the public adapters respect the dependency boundaries",
        "git ls-files and git log; physical line counts at the proposed revision "
        "and its baseline, static local import paths and a "
        "fresh interpreter; positive and negative pattern controls; "
        "a scratch repository whose flagged commits sit behind a merge's "
        "second parent and are deleted again",
        "exact",
    ),
    "tests/test_catalog_current.py": (
        "Workflow and YAML",
        "this catalogue matches the collected suite",
        "tools/gen_test_catalog.py",
        "exact",
    ),
    "tests/test_mutation_harness.py": (
        "Workflow and YAML",
        "the verdicts of tools/mutation_check.py: only pytest exit code 1 "
        "kills, 0 survives, any other code is an error; a selector must exit "
        "0 with a passing test on clean source, including one whose only "
        "match is deselected by addopts; the old text must match once, "
        "overlaps counted, in a file inside the package; corpus entries are "
        "validated and the corpus applies to the current source",
        "a toy project in tmp_path run by real pytest subprocesses, the "
        "source bytes on disk at each run; a scripted runner for the other "
        "exit codes",
        "exact",
    ),
    "tests/test_mutation_harness_sweep.py": (
        "Workflow and YAML",
        "tools/mutation_check.py restores the source after an exception, "
        "from atexit, on SIGTERM mid-run and, from its journal, on the run "
        "after a SIGKILL; a looping mutant is killed with its process group "
        "at the time limit; sweep counts, exit status, -k, --shard, "
        "--baseline-only, the empty corpus and the setup checks",
        "a toy project in tmp_path; a scripted runner; a harness process "
        "signalled while its mutated run waits; the pid of a test's child",
        "exact (bytes of the source)",
    ),
    "tests/test_mutation_harness_trees.py": (
        "Workflow and YAML",
        "tools/mutation_check.py --matrix lists every failing test file, "
        "--root sweeps a copy and leaves the tree byte-identical, a failed "
        "or unsafe copy is refused and removed, and every "
        "pytest and child process imports the mutated tree while another "
        "copy of the package is first on PYTHONPATH",
        "a toy project in tmp_path and a second one on PYTHONPATH; the file "
        "each process imported, logged by the toy tests; digests of both trees",
        "exact",
    ),
    "tests/test_mutation_harness_layout.py": (
        "Workflow and YAML",
        "tools/mutation_check.py run on a package that is not sft_wick under "
        "a source root that is not src, with the corpus outside the project, "
        "through --project-root, --package, --source-root and --corpus: "
        "baseline, kill, survivor, --matrix, --root, recovery after SIGKILL "
        "and the import probe; no command, environment, journal or output "
        "of those runs names sft_wick; bad layout options exit 3; the tool "
        "files name the default layout in one place",
        "a toy package toypkg under lib/ whose sitecustomize logs the "
        "command line and environment of every process; a second copy on "
        "PYTHONPATH and one in the project root; the source of the tool "
        "files, parsed",
        "exact",
    ),
    "tests/test_mutation_corpus.py": (
        "Workflow and YAML",
        "the corpus of tools/mutations/ has 15 historical and 15 operator "
        "entries, each old text occurs once in its file, no two entries "
        "write the same file text, a historical entry cites its fix and an "
        "existing CHANGELOG heading; docs/verification/kill_matrix.json names "
        "the current corpus by digest and only test files the fast suite still "
        "runs, records at least 29 kills and a classification and reason for "
        "every other mutant; tools/kill_matrix.py on a fixture (a "
        "classification dropped when its entry changes, a kill by a flaky "
        "test file alone refused) and the catalogue's kill column",
        "the current source and CHANGELOG; the node IDs pytest collects; a "
        "two-entry corpus and a hand-written sweep report",
        "exact",
    ),
    "tests/test_parent_gate.py": (
        "Workflow and YAML",
        "tools/parent_gate.py on a toy git repository: five changes whose new "
        "tests also pass on the parent (an assertion on a constant, approx with a "
        "tolerance above the value, assertions behind a false condition, a test of "
        "an unchanged function, a skipped test) are rejected as commits and as "
        "pull requests; a test that fails on the parent with an assertion, a "
        "refusal the parent lacks, a tightened existing test and an assertion in "
        "a fixture are accepted, also when raised while the parent's exception "
        "is handled or beside a crash; a failing own run of the parent or of the "
        "change is environment; names the change adds (import, monkeypatch, "
        "keyword, dataclass field) are not witnesses; a crash of the parent, an "
        "assert or a missing name inside its source and a refused option value "
        "share their own verdict; a time or memory limit on the parent is not a "
        "witness, and a process in a new session counts for the memory limit; an "
        "overlay that writes no report is not a pass; files outside src/ come "
        "from the change; a change without a source difference passes and one "
        "without a test is rejected; a run killed from outside, interrupted or "
        "with a crashed xdist worker gives no verdict, a stopped judge or replay "
        "kills its runs, and a replay that raises leaves no stop behind; a signal "
        "handler takes no lock and calls nothing, and a signal just after the "
        "reap sends nothing to the reaped pid; a process left in the run's group "
        "after the last poll is killed, and so is a run whose process table "
        "cannot be read; a process that reuses a pid the run saw is neither "
        "counted nor killed; the rules digest reads every module-level statement "
        "of the rule files, and a change to one of each kind changes it; exit "
        "codes, JSON and the job summary; an edit that keeps "
        "the base cancels no gate run; the page names the memory measure; the "
        "replay runs two changes at a time, resumes, refuses local paths and "
        "development names; the figures of docs/verification/parent_gate_replay.json "
        "follow from its commits, the workflow stays advisory while its rate is "
        "below 90 %, it names the fix commits of its range, "
        "matches the CHANGELOG's counts of tests failing before a fix, classes "
        "a commit as needing another dependency version only with that version "
        "named, and was made by the current rules; the replay page is current",
        "a toy package in tmp_path whose verdicts follow from its construction, "
        "run by real pytest subprocesses; git log; the CHANGELOG's counts",
        "exact",
    ),
    "tests/test_mutant_fuzz.py": (
        "Workflow and YAML",
        "the kill rule of tools/mutant_fuzz.py: records joined by seed, mode, "
        "route and integrator; a mutant fail over an unmutated pass kills, "
        "over an unmutated fail does not; an unmutated refusal with the fix's "
        "text and a rejected mutant value kills, another refusal (a guard of "
        "Expansion.evaluate the entry does not change among them), an error, "
        "an accepted value or a fail of non-finite values only does not; the "
        "forced draw modes change only what they name, refuse a case outside "
        "their precondition, and leave the default draw unchanged; each forced "
        "case has an admissible control; a case shared by entries runs once "
        "under the unmutated tree; the oracle cache lies outside the tree and "
        "reuses a lost row only under limits no larger; the joined row keeps "
        "both trees' values at the mutant's worst tag; a saved case file is "
        "read back as the cases ran; the driver files import no sft_wick",
        "hand-written fuzz records; drawn cases of validation/draw.py",
        "exact",
    ),
    "tests/test_degeneracy_witness.py": (
        "Workflow and YAML",
        "tools/degeneracy_witness.py: on a toy package whose mutant reads a "
        "kernel at the other leg order, a symmetric config is exercised and "
        "blind, an asymmetric one sees it, and configs that never run the "
        "changed line or run it with the condition false are not exercised; "
        "an if-test probe, a probe that raises, a mutant that raises, "
        "per-row attribution, the R-cache decision at the cache's kind, a "
        "changed result with the condition false is an error, and a package "
        "loaded from outside the tree is refused; the tolerance rule at its "
        "relative "
        "term, its floor and its boundary, a value moved with the condition "
        "off or missing on one side is an error, outcomes of arrays and "
        "messages compare, changed lines are numbered in the mutant file; "
        "docs/verification/blind_spots.json names the eight entries and every "
        "config with its tolerance, each row and cell state and the summary "
        "follow from the stored values, demo 1 to 3 cells match the CHANGELOG "
        "and demo notes, demo 4 has no exercised, blind cell, and the checker "
        "reports a tampered record",
        "a toy package and its mutant in tmp_path run in a child process; "
        "the CHANGELOG and demo READMEs for the expected demo cells",
        "exact; per-config tolerance stated in the record",
    ),
    "tests/test_generated_kills.py": (
        "Workflow and YAML",
        "docs/verification/generated_kills.json: each of the eight historical "
        "entries of the main line has a kill by a drawn case and is named by "
        "the digest of its path, old and new text; a value kill has the "
        "unmutated value inside its tolerance and the mutant's outside; a "
        "refusal kill has the unmutated refusal text of the entry and a "
        "mutant value outside the tolerance; a forced case's control passed "
        "under both trees; the two L0 kills carry the note that the entries "
        "are equivalent on L1 and L2; the checker reports a changed entry and "
        "a changed oracle",
        "the oracle values of validation/ recorded by tools/mutant_fuzz.py",
        "the tolerance of validation/compare.py stated per kill",
    ),
    "tests/test_generated_docs_in_sync.py": (
        "Workflow and YAML",
        "every committed file that a script writes (demo 2's error budget, "
        "table 1 and its order-1 diagrams, demo 3's diagram README) still "
        "holds the text its generator would write; demo 2's interpretation "
        "quotes the current quadrature errors and residual statistics; "
        "its diagonal figure includes every listed nonzero channel. The published drift ledgers match their inputs and numerical rows",
        "the generator's own source, parsed; independent recomputation "
        "from budget.npz, an analytical Brownian integral and independent OU integrals",
        "exact / displayed precision",
    ),
}

#: Kinds of reference, strongest first.
REFERENCE_KINDS = ("exact_analytic", "independent_code", "simulation",
                   "self_consistency", "none")
#: test file -> the strongest kind of reference one of its value checks of
#: repository code is compared with; see "Reference kinds" in the catalogue.
#: Keys in alphabetical order.
REFERENCE_KIND: dict[str, str] = {
    "tests/test_estimator_covariance.py": "exact_analytic",
    "tests/test_jax_wickir.py": "exact_analytic",
    "tests/test_wickir_gl_jax.py": "exact_analytic",
    "tests/test_sweep_threads.py": "self_consistency",
    "tests/test_moment_emulator.py": "exact_analytic",
    "tests/test_truncation_uq.py": "exact_analytic",
    "tests/test_R_contracted_vertex.py": "exact_analytic",
    "tests/test_external_functionals.py": "independent_code",
    "tests/test_time_weights.py": "independent_code",
    "tests/test_weight_cuts.py": "independent_code",
    "tests/test_readouts.py": "self_consistency",
    "tests/test_weighted_reference.py": "independent_code",
    "tests/test_weighted_sweep.py": "self_consistency",
    "tests/test_functionals_workflow.py": "self_consistency",
    "tests/test_amputation.py": "exact_analytic",
    "tests/test_ambiguous_user_names.py": "self_consistency",
    "tests/test_batch_reduction_reuse.py": "independent_code",
    "tests/test_c_propagator_gauss_legendre.py": "exact_analytic",
    "tests/test_callable_vertex_copies.py": "exact_analytic",
    "tests/test_canonical_method.py": "self_consistency",
    "tests/test_catalog_current.py": "none",
    "tests/test_certificate_hash_seed.py": "self_consistency",
    "tests/test_certify_imports.py": "independent_code",
    "tests/test_closed_form_dispatch_boundaries.py": "exact_analytic",
    "tests/test_coincident_external_labels.py": "exact_analytic",
    "tests/test_config_error_paths.py": "none",
    "tests/test_config_module_env.py": "none",
    "tests/test_connected_target.py": "exact_analytic",
    "tests/test_contraction_admission_rules.py": "independent_code",
    "tests/test_contraction_error_bound.py": "independent_code",
    "tests/test_contraction_workspace_budget.py": "independent_code",
    "tests/test_count_certificate.py": "independent_code",
    "tests/test_coupling_execution_plan.py": "exact_analytic",
    "tests/test_coupling_native_reads.py": "self_consistency",
    "tests/test_coupling_scale_invariance.py": "exact_analytic",
    "tests/test_coupling_structure_reuse.py": "exact_analytic",
    "tests/test_custom_cache_aliasing.py": "independent_code",
    "tests/test_d_dim_spatial.py": "exact_analytic",
    "tests/test_deductive_expansion.py": "exact_analytic",
    "tests/test_deductive_numerics.py": "exact_analytic",
    "tests/test_degeneracy_witness.py": "none",
    "tests/test_demo2_budget_cache.py": "none",
    "tests/test_demo2_kernels.py": "exact_analytic",
    "tests/test_demo2_moment_reference.py": "exact_analytic",
    "tests/test_demo3_levels.py": "exact_analytic",
    "tests/test_demo3_shot_noise.py": "exact_analytic",
    "tests/test_demo4_asymmetric_noise.py": "exact_analytic",
    "tests/test_demo4_order4_channel.py": "independent_code",
    "tests/test_demo5_white_noise.py": "independent_code",
    "tests/test_demo6_cubic_quartic.py": "independent_code",
    "tests/test_demo6_high_cumulants.py": "exact_analytic",
    "tests/test_demo6_static_vertices.py": "exact_analytic",
    "tests/test_demo7_shot3d.py": "independent_code",
    "tests/test_demo7_space.py": "independent_code",
    "tests/test_demo8_kernels.py": "independent_code",
    "tests/test_demo8_oscillator.py": "independent_code",
    "tests/test_demo8_reference.py": "independent_code",
    "tests/test_demo8_time_dependent_rate.py": "independent_code",
    "tests/test_demo8_white_noise_table.py": "independent_code",
    "tests/test_dense_contraction_backend.py": "independent_code",
    "tests/test_diag_C_offdiagonal.py": "exact_analytic",
    "tests/test_deprecation.py": "none",
    "tests/test_diag_fast_component_labels.py": "exact_analytic",
    "tests/test_diagonal_A_time_dependent.py": "exact_analytic",
    "tests/test_diagrams.py": "exact_analytic",
    "tests/test_drawing_style.py": "none",
    "tests/test_drawing_tikz.py": "none",
    "tests/test_dry_run_counts.py": "independent_code",
    "tests/test_dt_discretization.py": "self_consistency",
    "tests/test_dynamic_coupling.py": "exact_analytic",
    "tests/test_empty_order_selection.py": "independent_code",
    "tests/test_equal_time_nonlocal.py": "exact_analytic",
    "tests/test_eval_symbolic_batched.py": "self_consistency",
    "tests/test_evaluate_interpolation_accuracy.py": "none",
    "tests/test_evaluate_pipeline.py": "self_consistency",
    "tests/test_execution_controls.py": "self_consistency",
    "tests/test_expressions.py": "exact_analytic",
    "tests/test_wick_ir.py": "exact_analytic",
    "tests/test_wickir_eval_records.py": "self_consistency",
    "tests/test_wickir_eval_quadrature.py": "exact_analytic",
    "tests/test_wickir_eval_standalone.py": "exact_analytic",
    "tests/test_wickir_eval.py": "independent_code",
    "tests/test_factorized_coupling.py": "independent_code",
    "tests/test_factorized_public.py": "self_consistency",
    "tests/test_fields.py": "none",
    "tests/test_gauss_legendre_integrator.py": "independent_code",
    "tests/test_pointwise_modes.py": "exact_analytic",
    "tests/test_tensor_contraction_precision.py": "exact_analytic",
    "tests/test_distinct_damping_precision.py": "exact_analytic",
    "tests/test_marked_measure_precision.py": "exact_analytic",
    "tests/test_marked_contraction.py": "exact_analytic",
    "tests/test_sensitivity.py": "exact_analytic",
    "tests/test_moment_polynomial.py": "exact_analytic",
    "tests/test_mixed_tensor_polynomial.py": "exact_analytic",
    "tests/test_path_fisher.py": "exact_analytic",
    "tests/test_gaussian_quadratic.py": "exact_analytic",
    "tests/test_gaussian_quadratic_reuse.py": "exact_analytic",
    "tests/test_generated_docs_in_sync.py": "exact_analytic",
    "tests/test_generated_kills.py": "none",
    "tests/test_gl_chunked_integration.py": "exact_analytic",
    "tests/test_gl_chunking.py": "exact_analytic",
    "tests/test_adaptive_gl.py": "exact_analytic",
    "tests/test_undeclared_kinks.py": "exact_analytic",
    "tests/test_gl_refinement_errors.py": "exact_analytic",
    "tests/test_gl_external_cuts.py": "exact_analytic",
    "tests/test_gl_white_noise_kinks.py": "exact_analytic",
    "tests/test_treewidth.py": "exact_analytic",
    "tests/test_group_position_conflict.py": "independent_code",
    "tests/test_higher_cumulants.py": "exact_analytic",
    "tests/test_hormander_moments_reference.py": "exact_analytic",
    "tests/test_iso_c_value.py": "self_consistency",
    "tests/test_ito_moments_reference.py": "exact_analytic",
    "tests/test_kernel_argument_copies.py": "independent_code",
    "tests/test_certified_moments.py": "exact_analytic",
    "tests/test_exact_ou_integrator.py": "exact_analytic",
    "tests/test_kink_split_external_time.py": "exact_analytic",
    "tests/test_kink_split_nquad_couplings.py": "exact_analytic",
    "tests/test_l1_structure_guards.py": "exact_analytic",
    "tests/test_latex_local_coupling.py": "none",
    "tests/test_lazy_drawing_import.py": "none",
    "tests/test_literal_component_labels.py": "exact_analytic",
    "tests/test_local_callable_coupling.py": "independent_code",
    "tests/test_matrix_r_batched.py": "exact_analytic",
    "tests/test_matrix_r_evaluation.py": "exact_analytic",
    "tests/test_matrix_r_index_and_zero_dim.py": "exact_analytic",
    "tests/test_min_lag_boundaries.py": "exact_analytic",
    "tests/test_msr_numerics_regressions.py": "exact_analytic",
    "tests/test_multiplicative_noise_l1.py": "exact_analytic",
    "tests/test_mutant_fuzz.py": "none",
    "tests/test_mutation_corpus.py": "none",
    "tests/test_mutation_harness.py": "none",
    "tests/test_mutation_harness_layout.py": "none",
    "tests/test_mutation_harness_sweep.py": "none",
    "tests/test_mutation_harness_trees.py": "none",
    "tests/test_nonlocal_leg_order.py": "exact_analytic",
    "tests/test_nquad_callable_coupling.py": "exact_analytic",
    "tests/test_observable_label_collision.py": "independent_code",
    "tests/test_observable_operator_inputs.py": "independent_code",
    "tests/test_offdiagonal_c_tables.py": "exact_analytic",
    "tests/test_ou_uniform_factors.py": "independent_code",
    "tests/test_ou_white_cumulant.py": "exact_analytic",
    "tests/test_pairing_counter.py": "independent_code",
    "tests/test_parent_gate.py": "none",
    "tests/test_perturbation.py": "exact_analytic",
    "tests/test_carma.py": "exact_analytic",
    "tests/test_diagram_ode.py": "exact_analytic",
    "tests/test_panel_recursion.py": "exact_analytic",
    "tests/test_propagator_cache_identity.py": "self_consistency",
    "tests/test_propagator_dispatch.py": "exact_analytic",
    "tests/test_c_table_certificate.py": "exact_analytic",
    "tests/test_propagator_lookup_cache.py": "none",
    "tests/test_propagators.py": "none",
    "tests/test_qmc_coupling_chunks.py": "exact_analytic",
    "tests/test_qmc_replicas.py": "exact_analytic",
    "tests/test_qmc_sobol_bits.py": "independent_code",
    "tests/test_quadratic_exact_contraction.py": "exact_analytic",
    "tests/test_quadratic_mixed_exactness.py": "exact_analytic",
    "tests/test_quadratic_mixed_rounding.py": "exact_analytic",
    "tests/test_quadratic_symmetrization.py": "exact_analytic",
    "tests/test_quadratic_white_reference_parity.py": "exact_analytic",
    "tests/test_r_cache_mismatch.py": "exact_analytic",
    "tests/test_rate_spline_limits.py": "exact_analytic",
    "tests/test_repo_hygiene.py": "none",
    "tests/test_resum.py": "independent_code",
    "tests/test_resource_compare.py": "self_consistency",
    "tests/test_resource_controls.py": "none",
    "tests/test_quenched_spectral.py": "exact_analytic",
    "tests/test_scalar_coupling_reads.py": "self_consistency",
    "tests/test_scalar_kernel_grid.py": "independent_code",
    "tests/test_self_energy_grid.py": "exact_analytic",
    "tests/test_self_energy_targets.py": "exact_analytic",
    "tests/test_selfconsistency.py": "exact_analytic",
    "tests/test_simplify.py": "exact_analytic",
    "tests/test_spec_wrapper_aliasing.py": "exact_analytic",
    "tests/test_spectral.py": "exact_analytic",
    "tests/test_tabulated_response.py": "exact_analytic",
    "tests/test_tabulated_covariance.py": "exact_analytic",
    "tests/test_tabulated_yaml.py": "exact_analytic",
    "tests/test_sweep_component_tuples.py": "exact_analytic",
    "tests/test_sweep_integrand_reuse.py": "exact_analytic",
    "tests/test_sweep_selectors.py": "independent_code",
    "tests/test_initial_state.py": "exact_analytic",
    "tests/test_mean_observables.py": "exact_analytic",
    "tests/test_grouped_vertices.py": "exact_analytic",
    "tests/test_shifted_times.py": "exact_analytic",
    "tests/test_grouped_workflow.py": "exact_analytic",
    "tests/test_grouped_ir.py": "self_consistency",
    "tests/test_campbell.py": "independent_code",
    "tests/test_random_coupling.py": "independent_code",
    "tests/test_network_components.py": "independent_code",
    "tests/test_linear_hawkes.py": "independent_code",
    "tests/test_markov_embedding.py": "independent_code",
    "tests/test_kramers_moyal_vertices.py": "exact_analytic",
    "tests/test_system_t_min.py": "independent_code",
    "tests/test_table_limits.py": "exact_analytic",
    "tests/test_time_variable_recipe.py": "self_consistency",
    "tests/test_trusted_cache_delegates.py": "exact_analytic",
    "tests/test_typed_canonical_key.py": "independent_code",
    "tests/test_user_hook_arguments.py": "exact_analytic",
    "tests/test_validate_run_parity.py": "none",
    "tests/test_validation_demo_package.py": "independent_code",
    "tests/test_validation_demos.py": "exact_analytic",
    "tests/test_validation_draw.py": "none",
    "tests/test_validation_fuzz.py": "independent_code",
    "tests/test_validation_hierarchy.py": "exact_analytic",
    "tests/test_validation_imports.py": "none",
    "tests/test_validation_lower.py": "exact_analytic",
    "tests/test_validation_lower_v042.py": "independent_code",
    "tests/test_validation_worker.py": "self_consistency",
    "tests/test_value_certificate.py": "exact_analytic",
    "tests/test_variational_perturbation.py": "independent_code",
    "tests/test_vectorized_r_time.py": "self_consistency",
    "tests/test_version_compare.py": "exact_analytic",
    "tests/test_wick.py": "exact_analytic",
    "tests/test_workflow.py": "exact_analytic",
    "tests/test_workflow_cli.py": "independent_code",
    "tests/test_workflow_config.py": "self_consistency",
    "tests/test_workflow_corpora.py": "none",
    "tests/test_workflow_schema.py": "none",
    "tests/test_workflow_serve.py": "self_consistency",
    "tests/test_workflow_mcp.py": "exact_analytic",
    "tests/test_yaml_alias_expansion.py": "none",
    "tests/test_yaml_merge_limit.py": "none",
    "tests/test_yaml_spec_coverage.py": "exact_analytic",
}


def collect_counts() -> Counter:
    """``{test file: number of collected tests}`` from pytest.

    Counts what CI runs: every test except the ``slow`` benchmarks.  The
    ``heavy`` tests, which the local default deselects, are counted.
    """
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "-m",
            "not slow",
            "tests/",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"pytest collection failed (exit {proc.returncode}):\n"
            f"{proc.stdout}\n{proc.stderr}"
        )
    counts: Counter = Counter()
    for line in proc.stdout.splitlines():
        m = re.match(r"^(tests/test_[^:]+\.py)::", line)
        if m:
            counts[m.group(1)] += 1
    if not counts:
        raise RuntimeError(f"pytest collected nothing:\n{proc.stdout}\n{proc.stderr}")
    return counts


def test_files() -> list[str]:
    return sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tests").glob("test_*.py"))


def _approx_audit_lines():
    """Render the approx-audit paragraph FROM the measurement.

    0.4.1 stated this partition as prose and it did not add up: 108 + 29 + 15
    + 22 + 2 = 176 against a stated total of 207, because 29 and 15 were
    carried over from an earlier 173-site run while the total was updated.
    ``tests/test_catalog_current.py`` could not catch it, because it
    regenerates the catalogue from these same literals and compares the two.
    A figure that describes a measurement must be READ from it, which is what
    this does: ``tools/approx_audit.py`` writes the JSON during a normal
    instrumented run.
    """
    import json

    path = ROOT / "docs" / "verification" / "approx_audit_summary.json"
    if not path.exists():  # pragma: no cover
        return [
            "   The approx-audit summary is missing; regenerate it with",
            "   ``PYTHONPATH=tools pytest tests/ -m 'not slow' -p approx_audit``.",
        ]
    d = json.loads(path.read_text())
    b = d["buckets"]
    assert sum(b.values()) == d["total_sites"], (
        f"approx_audit_summary.json does not partition its own total: "
        f"{sum(b.values())} != {d['total_sites']}"
    )

    lines = [
        f"   Classified by the plugin over {d['total_sites']} runtime sites:",
        f"   {b['rel_in_force']} have their ``rel`` in force,",
        f"   {b['explicit_abs']} pass an explicit ``abs=``",
        f"   ({d['explicit_abs_zero']} of them ``abs=0.0``),",
        f"   {b['compared_to_zero']} compare against zero on the default floor",
        "   (where the floor is the intent, not a defect), and",
        f"   **{b['weakened']} are weakened by the floor**.",
    ]
    if b["weakened"]:
        lines += [
            f"   Those {b['weakened']} still enforce between",
            f"   {d['weakened_effective_rel_min']:.1e} and"
            f" {d['weakened_effective_rel_max']:.1e} relative, looser than the",
            "   row states, but a real check in every case.  They fall in "
            + ", ".join(
                f"``{f.split('/')[-1]}`` ({n})"
                for f, n in d["weakened_per_file"].items()
            )
            + ".",
            "   See `issue #5 <https://github.com/StatFieldTheory/sft-wick/"
            "issues/5>`_.",
        ]
    else:
        lines += [
            "   This inventory detected no implicit-floor weakening.",
            "   ``test_every_approx_rel_site_states_its_abs`` in",
            "   ``tests/test_catalog_current.py`` requires an explicit",
            "   ``abs=`` wherever ``rel=`` is written; it does not establish",
            "   which of two explicit tolerances dominates a comparison.",
        ]
    lines.append(
        f"   Sites classified as vacuous by the plugin: " f"**{d['vacuous']}**."
    )
    lines += [
        "   These are plugin classifications, not general tolerance calibration:",
        "   its omitted-``rel`` record with an explicit ``abs`` does not fully",
        "   represent pytest's absolute-only semantics, and casting complex",
        "   expected values to float discards their imaginary magnitudes.",
        "   The original assertions are delegated unchanged to pytest.",
    ]
    return lines


def load_kill_matrix() -> dict | None:
    """The kill matrix of the mutation corpus, or None without the file."""
    import json

    if not KILL_MATRIX.exists():
        return None
    return json.loads(KILL_MATRIX.read_text(encoding="utf-8"))


def _kills_per_file(kill_matrix: dict) -> Counter:
    """``{test file: mutants under which one of its tests failed}``."""
    kills: Counter = Counter()
    for mutant in kill_matrix["mutants"]:
        if mutant["verdict"] == "KILLED":
            kills.update(set(mutant["failed_files"]))
    return kills


def _swept_against(kill_matrix: dict) -> str:
    """The sentence that gives the number of tests the rows were swept
    against: one number, or the lowest and highest when rows were swept at
    different times."""
    counts = sorted({m["fast_suite_tests"] for m in kill_matrix["mutants"]
                     if m.get("fast_suite_tests") is not None})
    if len(counts) > 1:
        return (f"The rows were swept against the {counts[0]} to {counts[-1]} "
                "tests the fast suite collected then;")
    count = counts[0] if counts else kill_matrix.get("fast_suite_tests", "?")
    return f"The sweep ran the {count} tests the fast suite collected then;"


def _kill_matrix_lines(kill_matrix: dict) -> list[str]:
    """The closing section: the sweep's totals and the surviving mutants."""
    mutants = kill_matrix["mutants"]
    survivors = [m for m in mutants if m["verdict"] != "KILLED"]
    lines = [
        "Mutation kill matrix",
        "--------------------",
        "",
        f"The local default suite killed {kill_matrix['killed']} of the "
        f"{len(mutants)} mutants of",
        "``tools/mutations/``; the *Killed mutants* column above counts, per",
        "file, the mutants under which one of its tests failed.  The sweep and",
        "the classification of survivors are described in :doc:`mutation`.",
        _swept_against(kill_matrix),
        "a test added since has no kills until the next sweep.",
        "",
        "Surviving mutants",
        "~~~~~~~~~~~~~~~~~",
        "",
    ]
    if not survivors:
        return lines + ["Every mutant was killed.", ""]
    lines += [
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 30 12 16 42",
        "",
        "   * - Mutant",
        "     - Kind",
        "     - Classification",
        "     - Reason",
    ]
    for m in survivors:
        lines += [
            f"   * - ``{m['label']}``",
            f"     - {m['kind']}",
            f"     - {m.get('classification') or 'unclassified'}",
            f"     - {m.get('reason') or ''}",
        ]
    return lines + [""]


def load_blind_spots() -> dict | None:
    """The degeneracy witness record, or None without the file."""
    import json

    if not BLIND_SPOTS.exists():
        return None
    return json.loads(BLIND_SPOTS.read_text(encoding="utf-8"))


def _short(label: str) -> str:
    return label.removeprefix("historical-")


def _blind_spot_lines(record: dict) -> list[str]:
    """The section on which demo configuration sees which historical
    mutant, from ``tools/degeneracy_witness.py``."""
    states = {(c["config"], c["mutant"]): c["state"] for c in record["cells"]}
    labels = [m["label"] for m in record["mutants"]]
    lines = [
        "Demo configurations and historical mutants",
        "------------------------------------------",
        "",
        "``tools/degeneracy_witness.py`` evaluated each demo configuration at",
        f"one point under each of the {len(labels)} historical mutants of "
        "the main line",
        "(``docs/verification/blind_spots.json``, described in "
        ":doc:`mutation`).",
        "A mutant is *exercised, blind* for a configuration when the condition",
        "under which it changes its function holds there and the",
        "configuration's values do not move beyond its tolerance; *not",
        "exercised* mutants (changed lines never run, or the condition never",
        "holds) are not listed.",
        "",
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 34 8 29 29",
        "",
        "   * - Configuration",
        "     - Demo",
        "     - Exercised, blind",
        "     - Sees",
    ]
    for config in record["configs"]:
        cid = config["id"]
        blind = [_short(m) for m in labels
                 if states[(cid, m)] == "exercised, blind"]
        sees = [_short(m) for m in labels if states[(cid, m)] == "sees"]
        lines += [
            f"   * - ``{cid}``",
            f"     - {config['demo'].removeprefix('demo')}",
            f"     - {', '.join(blind) or 'none'}",
            f"     - {', '.join(sees) or 'none'}",
        ]
    return lines + [""]


def load_generated_kills() -> dict | None:
    """The record of the drawn cases that kill the historical mutants, or
    None without the file."""
    import json

    if not GENERATED_KILLS.exists():
        return None
    return json.loads(GENERATED_KILLS.read_text(encoding="utf-8"))


def _g(value, digits: int = 3) -> str:
    return "none" if value is None else f"{value:.{digits}g}"


def _generated_kill_lines(record: dict) -> list[str]:
    """The section on the drawn case that kills each historical mutant,
    from ``tools/generated_kills.py``."""
    lines = [
        "Drawn cases that kill the historical mutants",
        "--------------------------------------------",
        "",
        "``tools/mutant_fuzz.py`` ran cases drawn by ``validation/draw.py``",
        "under the unmutated source and under each historical mutant and",
        "judged both against the oracle of ``validation/``",
        "(``docs/verification/generated_kills.json``, described in",
        ":doc:`mutation`).  A *value* kill is an unmutated pass and a mutant",
        "fail; a *refusal* kill is an unmutated refusal with the text the",
        "entry removes and a mutant value the oracle rejects.  The values are",
        "those of the mutant's worst row under the first integrator listed;",
        "the tolerance is the one that row was held to.",
        "",
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 26 8 18 12 9 9 9 9",
        "",
        "   * - Mutant",
        "     - Seed",
        "     - Mode, route",
        "     - Integrator",
        "     - Rule",
        "     - Oracle",
        "     - Mutant value",
        "     - Tolerance",
    ]
    for entry in record["entries"]:
        kill = entry["kill"]
        if kill is None:
            lines += [f"   * - {_short(entry['label'])}", "     - none",
                      "     - not killed", "     -", "     -", "     -",
                      "     -", "     -"]
            continue
        lines += [
            f"   * - {_short(entry['label'])}",
            f"     - {kill['seed']}",
            f"     - {kill['mode']}, {kill['route']}",
            f"     - {', '.join(entry['methods_killed'])}",
            f"     - {kill['rule']}",
            f"     - {_g(kill['oracle'], 6)}",
            f"     - {_g(kill['mutant'], 6)}",
            f"     - {_g(kill['allowed'])}",
        ]
    return lines + [""]


def _check_reference_kinds(files: list[str]) -> None:
    """Raise SystemExit when a test file has no kind or a kind is unknown."""
    missing = [f for f in files if f not in REFERENCE_KIND]
    if missing:
        raise SystemExit("tools/gen_test_catalog.py: add REFERENCE_KIND entries for "
                         + ", ".join(missing))
    unknown = sorted(f"{f} ({k!r})" for f, k in REFERENCE_KIND.items()
                     if k not in REFERENCE_KINDS)
    if unknown:
        raise SystemExit("tools/gen_test_catalog.py: unknown REFERENCE_KIND values for "
                         + ", ".join(unknown) + "; use one of " + ", ".join(REFERENCE_KINDS))


def _kind(name: str) -> str:
    return name.replace("_", " ")


REFERENCE_KIND_PROSE = [
    "Reference kinds",
    "---------------",
    "",
    "The *Kind* column names the strongest kind of reference that one of the",
    "file's value checks of repository code (the package, ``examples/``,",
    "``validation/``, ``tools/``) is compared with:",
    "",
    "- **exact analytic**: a closed form; a hand count of pairings, diagrams",
    "  or orderings; a hand-derived exact value; exact rational arithmetic of",
    "  a hand-derived formula; a closed form in extended precision (mpmath);",
    "  the solution of a Lyapunov equation of a linear system.",
    "- **independent code**: a value computed by code that shares no code",
    "  with the package: the moment hierarchies of ``examples/reference/``",
    "  and ``validation/``, scipy quadrature of a defining or hand-reduced",
    "  integral, Gauss-Hermite oracles, brute-force enumeration",
    "  (``tests/brute_wick.py``, or an exact enumeration of the package's own",
    "  coefficient arrays).",
    "- **simulation**: Monte Carlo of the stochastic process.",
    "- **self consistency**: the package against itself: another route,",
    "  integrator or backend, a cache round trip, an invariance, a pinned",
    "  earlier output.",
    "- **none**: no value computed by repository code is compared with a",
    "  reference: refusals and their text, types, identities, call counts,",
    "  file contents, tooling.",
    "",
    "Where a file holds checks of several kinds:",
    "",
    "- A zero sets the kind only when the same file checks a nonzero value of",
    "  the same quantity on the same code path, or when an earlier version of",
    "  the code got that zero wrong.",
    "- A check that validates the reference, or a fact about a dependency the",
    "  file then relies on, does not set the kind; the comparison of",
    "  repository code with that reference does.",
    "- An exact enumeration whose inputs are the package's own intermediate",
    "  objects is independent code, not exact analytic.",
    "- A check that runs no repository code, only a dependency such as scipy,",
    "  does not set the kind.  ``test_evaluate_interpolation_accuracy.py``",
    "  compares scipy's interpolation with a closed form, the fact behind the",
    "  package's choice of ``method='linear'``, so its kind is none although",
    "  its reference column names a closed form.",
    "- At a remaining tie between two readings, the weaker kind.",
    "",
]


def _reference_kind_lines(files: list[str]) -> list[str]:
    """The section on reference kinds: definitions, counts, the ``none`` files."""
    counts = Counter(REFERENCE_KIND[f] for f in files)
    lines = [*REFERENCE_KIND_PROSE,
             ".. list-table::", "   :header-rows: 1", "   :widths: 40 20", "",
             "   * - Kind", "     - Files"]
    for kind in REFERENCE_KINDS:
        lines += [f"   * - {_kind(kind)}", f"     - {counts.get(kind, 0)}"]
    lines += ["", "Files with no reference", "~~~~~~~~~~~~~~~~~~~~~~~", "",
              ".. list-table::", "   :header-rows: 1", "   :widths: 30 70", "",
              "   * - File", "     - What is checked"]
    for f in files:
        if REFERENCE_KIND[f] == "none":
            lines += [f"   * - ``{f.removeprefix('tests/')}``", f"     - {FILE_META[f][1]}"]
    return lines + [""]


def render(counts: Counter, kill_matrix=FROM_FILE,
           blind_spots=FROM_FILE, generated_kills=FROM_FILE) -> str:
    """The catalogue page; ``kill_matrix`` is :data:`KILL_MATRIX` read by
    default, a matrix, or None for none, and ``blind_spots`` and
    ``generated_kills`` likewise :data:`BLIND_SPOTS` and
    :data:`GENERATED_KILLS`."""
    if kill_matrix is FROM_FILE:
        kill_matrix = load_kill_matrix()
    if blind_spots is FROM_FILE:
        blind_spots = load_blind_spots()
    if generated_kills is FROM_FILE:
        generated_kills = load_generated_kills()
    kills = _kills_per_file(kill_matrix) if kill_matrix else None
    files = test_files()
    missing = [f for f in files if f not in FILE_META]
    if missing:
        raise SystemExit(
            "tools/gen_test_catalog.py: add FILE_META entries for " + ", ".join(missing)
        )
    _check_reference_kinds(files)
    by_subject: "OrderedDict[str, list]" = OrderedDict((s, []) for s in SUBJECTS)
    for f in files:
        subject, what, ref, tol = FILE_META[f]
        by_subject[subject].append((f, what, ref, tol, counts.get(f, 0)))

    total = sum(counts.get(f, 0) for f in files)
    lines = [
        ".. This file is GENERATED by tools/gen_test_catalog.py; do not edit.",
        "",
        "Validation catalogue",
        "====================",
        "",
        f"The suite has **{total} tests** in {len(files)} files (parametrised",
        "cases counted individually).  Each row names what is checked, the",
        "independent reference it is checked against, and the tolerance.",
        "Regenerate with ``python tools/gen_test_catalog.py`` (also run by",
        "``make -C docs html``); ``tests/test_catalog_current.py`` fails when",
        "this page is out of date.",
        "",
        ".. caution::",
        "",
        "   The tolerances below are the ones the tests are *written* to",
        "   assert.  ``pytest.approx(x, rel=...)`` without an explicit",
        "   ``abs=`` compares against ``max(rel * expected, 1e-12)``, so",
        "   wherever the compared quantity is small the 1e-12 default floor",
        "   is what is actually enforced.  Which sites those are depends on",
        "   the runtime magnitude of each compared value and cannot be read",
        "   off the source, so it is measured:",
        "   ``PYTHONPATH=tools pytest tests/ -m 'not slow' -p approx_audit`` records the",
        "   comparison-site observations (``tools/approx_audit.py``).",
        "",
        *_approx_audit_lines(),
        "",
        "   Two sites could accept a zero result: the enforced tolerance",
        "   exceeded the quantity compared. Both are now fixed:",
        "   a deep-domain ``Φ`` check in",
        "   ``test_closed_form_dispatch_boundaries.py`` and the",
        "   ``γ = 1/σ_t`` corner of the shot-noise dispatcher check in",
        "   ``test_demo3_shot_noise.py``.  **Neither was enforced in v0.4.0.**",
        "   In both cases the code was correct but the test did not exclude zero:",
        "   the behaviour each was meant to check is independently confirmed",
        "   (``Φ`` is T-independent to 2e-16 deep in the domain; the two",
        "   dispatcher branches are bit-identical at every corner).  So no",
        "   released number is affected; what was overstated is the suite's",
        "   coverage, not its results.",
        "",
    ]
    for subject, rows in by_subject.items():
        if not rows:
            continue
        n_sub = sum(r[4] for r in rows)
        lines += [
            subject,
            "-" * len(subject),
            "",
            f"*{n_sub} tests in {len(rows)} files.*",
            "",
            ".. list-table::",
            "   :header-rows: 1",
            "   :widths: " + ("20 32 22 9 9 8" if kills is None
                             else "19 29 20 9 9 7 7"),
            "",
            "   * - File",
            "     - What is checked",
            "     - Reference",
            "     - Kind",
            "     - Tolerance",
            "     - Tests",
        ]
        if kills is not None:
            lines.append("     - Killed mutants")
        for f, what, ref, tol, n in rows:
            lines += [
                f"   * - ``{f.removeprefix('tests/')}``",
                f"     - {what}",
                f"     - {ref}",
                f"     - {_kind(REFERENCE_KIND[f])}",
                f"     - {tol}",
                f"     - {n}",
            ]
            if kills is not None:
                lines.append(f"     - {kills.get(f, 0)}")
        lines.append("")
    lines += _reference_kind_lines(files)
    if kill_matrix:
        lines += _kill_matrix_lines(kill_matrix)
    if blind_spots:
        lines += _blind_spot_lines(blind_spots)
    if generated_kills:
        lines += _generated_kill_lines(generated_kills)
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if the committed catalogue is stale",
    )
    args = ap.parse_args(argv)
    text = render(collect_counts())
    if args.check:
        current = OUT.read_text() if OUT.exists() else ""
        if current != text:
            print(f"{OUT} is stale; run python tools/gen_test_catalog.py")
            return 1
        print(f"{OUT} is current")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
