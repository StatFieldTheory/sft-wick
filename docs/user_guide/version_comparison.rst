Comparing numerical results across versions
===========================================

``sft-wick compare-versions`` runs the same cases against two local sft-wick
versions and writes a JSON report. The inputs may be local wheels, directories
containing an installed ``sft_wick`` package, or source trees. The command
starts a fresh process for each case and version, with the same interpreter
and dependencies. Configure any dependencies needed by older releases in
that environment.

Create a corpus manifest containing one or more workflow configurations.
Resolve paths relative to the manifest. Each workflow still resolves its own
input paths relative to its YAML file. Use ``inputs`` to list additional local
files read by the case, such as files imported by a callable module.

.. code-block:: yaml

   cases:
     - id: brownian-pinned
       config: pinned.yaml
     - id: shot-noise
       config: shot_noise.yaml
       inputs: [shot_noise_covariance.py]

.. code-block:: console

   sft-wick compare-versions corpus.yaml \
     --baseline sft_wick-0.6.1-py3-none-any.whl --candidate source-tree \
     --declared changes.yaml --json drift.json

The comparison disables workflow outputs and expansion and propagator caches.
The workers run the workflow stages serially and fix the Python hash seed.
QMC workflows require a fixed ``sweep.seed``.
The CLI limits the time for each case and version to ``--timeout`` seconds
(300 by default). Use ``--force`` to replace an existing report.

Each workflow row in the report is the sum across diagrams at one perturbative
order and one set of sweep coordinates. Rows match by coordinates, including
external times and components when present. This makes the comparison
independent of diagram indices. One reported error for each side is the sum
of the per-diagram errors at that row, with no assumption of independent
errors.

The numerical comparison uses the following classifications.

* ``bitwise`` means identical binary64 values.
* ``round-off`` means an absolute difference no larger than
  ``4.5e-16 * max(abs(baseline), abs(candidate))``.
* ``within uncertainty`` means a larger difference within the sum of the
  two reported error envelopes on QMC runs. This still needs a declaration.
* ``moved`` means a difference beyond round-off without the QMC condition.
* ``redrawn`` marks a QMC movement explicitly declared as a sampling change.

A declaration names a case and a subset of its row coordinates, specifies
the version change, and gives a reason. A row can match one declaration.
An empty ``where`` selects all moved rows of the named case. A declaration may
classify a QMC movement as ``moved`` or ``redrawn``.

.. code-block:: yaml

   changes:
     - case: brownian-pinned
       where: {order: 0, t_y: 0.65}
       kind: moved
       reason: Split quadrature at the pinned external time.

The report records the baseline and candidate values, error estimates,
declarations, and input fingerprints. A wheel fingerprint covers the
archive bytes. A source or installed-tree fingerprint covers the Python
files under ``sft_wick`` and its version metadata. A refusal, missing row,
or undeclared movement fails the gate and the CLI exits with status 1.

Independent references and release decisions
--------------------------------------------

Pass ``--references references.yaml`` to compare each measured value to an
independent result. Each entry must select exactly one physical row. Supply
a source that others can use to reproduce the reference.

.. code-block:: yaml

   references:
     - case: brownian-pinned
       where: {order: 0, t_y: 0.65}
       value: 0.43875
       source: Integral of min(t, 0.65) - 0.2 from t=0.2 to t=1.4.

Use ``--gate default-change`` when changing a numerical default. A
declared movement can still fail if it takes a row further from the
reference or leaves its direction unresolved. A stochastic error estimate
is insufficient to establish the direction of a QMC redraw. In the
report, ``measured_classification`` records the old-to-new comparison,
and ``reference_verdict`` records what the independent reference establishes.
The :doc:`published ledger </verification/release_drift>` shows a historical
example. Each row can be identified by its case and physical coordinates.

For a reference with a known absolute error, set ``reference_atol``.
If both numerical paths have certified absolute error bounds, add
``baseline_bound``, ``candidate_bound``, and a ``bound_source`` explaining
their derivation. Overlapping distance intervals give an indeterminate
direction. Reported QMC sampling errors alone do not certify these bounds.

Release policy
~~~~~~~~~~~~~~

* For a default change, run the previous release and candidate against
  the same frozen inputs, keeping controls alongside affected rows.
  Publish the reference-gated rows and their artifact and input identities.
  An observed regression against an independent reference blocks the change.
* Before deprecating a numerical path, exercise the old and proposed
  replacement paths on every row served by the old path. Configure the
  ``replacement_atol`` and its ``calibration`` source for each row.
  Supply the replacement path's manifest with ``--candidate-corpus``
  using the same case IDs and coordinates and run ``--gate deprecation``.
  The replacement must reproduce both the old result and the independent
  reference within the calibrated allowance. Archive both manifests.
  When exercising two routes from the same install, select the
  replacement in the executed driver or workflow configuration.
  Listing different provenance files in ``inputs`` cannot establish a
  change of route.
* Keep the old entry point callable for one minor release. At its
  declaration, use the package's direct PEP 702 decorator alias
  ``@deprecated_api("...")`` from ``sft_wick._deprecation``. Give the
  replacement, deprecation and removal versions, and ledger row in a string
  literal. A type checker with deprecation diagnostics enabled can then
  flag calls, and a running caller receives a ``DeprecationWarning``.
* On removal in the following minor release, keep a tombstone at the
  original import path for two minor releases. Its call to
  ``removed_api(name, replacement=..., removed_in=..., ledger_row=...)``
  raises a ``ValueError`` that identifies the replacement and evidence.
* Reproduce an article's published values using the archived version DOI.
  Byte-identity claims across minor releases apply to physical rows
  recorded as ``bitwise``.

Cases using the Python API
--------------------------

For a case spanning releases that use different YAML interfaces, supply a
local Python driver and the method it runs. The driver imports from the
version selected by the worker. Its zero-argument ``run()`` returns a list of
dicts with unique ``coordinates``, a finite numerical ``value``, and an
``error`` (a nonnegative finite number or ``None``). Use paths relative to
the driver file for adjacent input files. Set a fixed seed in QMC drivers
so both versions receive the same sampling input.

.. code-block:: yaml

   cases:
     - id: shot-noise-python
       driver: shot_noise_comparison.py
       method: gauss_legendre
