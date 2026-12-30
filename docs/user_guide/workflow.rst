Workflow API (L1 + L2)
======================

The :mod:`sft_wick.workflow` subpackage is the recommended entry
point for typical use.  It wraps the full pipeline (physics spec →
perturbative expansion → propagator cache → numerical sweep) into five
immutable types and two orchestration helpers.

Which layer to use
------------------

**Default to L2 (YAML + CLI).**  A config file is reproducible,
diff-able, easy to share, identical on a laptop and a cluster, and
supports quick parameter scans via ``--override``. YAML and Python build
the same L1 system. To specify :ref:`random initial conditions and noise
injection <driving-cumulants>` together, use ``system.cumulants`` in YAML
or ``System.from_cumulants`` in Python.

Use **L1 Python** when you need to:

- drive the sweep from inside a larger script (e.g. a grid search
  that builds dozens of systems programmatically)
- attach non-trivial pre- or post-processing that isn't expressible
  as a YAML ``output`` block
- iterate rapidly in a notebook where the YAML round-trip is friction

Drop to the **raw L0 API** (``Field``, ``Vertex``, ``Action``,
``compute_moment``, ``PropagatorCache``, ``DiagramIntegrand``) only
when you need fine-grained control over diagonal/isotropic
simplification flags or contraction engines that the L1 defaults
don't expose.

Quick start: L2 (config file)
-----------------------------

A minimal but complete config covering the demo1 two-component
system at orders 0, 2, 4:

.. code-block:: yaml

   # demo1_config.yaml
   system:
     field: {name: phi, n_components: 2}
     linear: {type: diagonal, gamma: [1.0, 1.0]}
     vertices:
       - name: F
         coupling:                              # bare F tensor;
           - [[0.0, 0.0], [0.0, 1.0]]           # MSR factor applied
           - [[0.0, 0.5], [0.5, 0.0]]           # automatically
     noise:
       kappa2:
         type: separable_translation
         temporal: {type: exponential, lam: 0.05, sigma_t: 0.3}
         spatial:  {type: exponential, sigma_x: 1.0}

   expand:
     observable: ["phi_a(x)", "phi_b(y)"]
     orders: [0, 2, 4]

   propagators: {t_max: 15.0, n_grid_t: 60}

   sweep:
     positions_grid: {x: [0.0], y: [0.0, 0.5, 1.0, 2.5]}
     t_final_grid: [1.0, 15.0]
     component_pairs: [[0, 0], [1, 1]]
     n_samples: 8192
     seed: 42

   output:
     - {type: table, format: markdown, path: results.md}
     - {type: npz, path: results.npz}
     - {type: plot, x: y, hue: order, facet_col: t_final, path: result.png}

Run it:

.. code-block:: bash

   sft-wick run demo1_config.yaml                  # full pipeline
   sft-wick run demo1_config.yaml --override sweep.seed=7
   sft-wick run demo1_config.yaml --dry-run        # validate + summarize
   sft-wick validate demo1_config.yaml             # check only, run nothing

The CLI is registered on install; ``--override key=value`` sets any
key the schema allows, including one the file leaves out (the value is
read as one YAML scalar, no ``eval``).  Larger
examples exercising non-local vertices, closed-form :math:`C`
hooks, and dynamic couplings live in ``examples/demo1_config.yaml``
and ``examples/demo2_config.yaml``.

Save and verify a run record
----------------------------

Add a ``record`` output with a path to save a JSON run record:

.. code-block:: yaml

   output:
     - {type: record, path: quickstart-record.json}

In a separate installation, replay the recorded workflow with:

.. code-block:: bash

   sft-wick verify quickstart-record.json --json

The record captures the declarative inputs after CLI overrides, the resolved
configuration, the ordered WickIR digest, runtime versions, and diagram and
total rows. The propagator digest covers the resolved R/C model, build
settings, dispatch and any declared sources used by propagation. The build
digest covers the installed package files by relative path and SHA-256,
excluding Python bytecode caches. The replay report lists both build digests
and indicates whether they agree. Legacy records have no recorded build digest.
Verification checks configuration integrity before evaluating and compares
WickIR, propagator identity, ordered coordinates, uncertainty kinds and
numerical results after replay. The numerical comparison
uses a relative tolerance of ``1e-12`` with zero absolute tolerance. A checksum
detects changes to the recorded configuration and does not authenticate it.

Use inline arrays and disable file caches. Record output requires strict
configuration keys and a reproducible seed for QMC. Replay generates only
a temporary record. The
``uncertainty_kind`` arrays align with the two ordered result tables.
Ordinary QMC diagram errors are labelled ``qmc_legacy_error``, including
zero fallback values and the sub-batch estimate where sampled. Totals
without estimates are labelled ``not_estimated``.

For a workflow with Python module hooks, create the record with
``sft-wick run``. The command snapshots the Python files named by the
configuration and runs against those bytes in a fresh interpreter. List
additional local Python dependencies under the record output's
``source_files`` field. Paths are relative to the workflow YAML.

Provide the same relative Python files when verifying the result. The
verifier checks their SHA-256 digests before starting the new interpreter.

.. code-block:: bash

   sft-wick verify run.json --trusted-source-root path/to/local/sources

Use this option with sources you trust to execute on your machine. Run
records track the declared files. External data and interpreter state used
by a Python hook remain the responsibility of that hook.

Check against an independent moment hierarchy
---------------------------------------------

Use a trusted source distribution containing the reference hierarchy.
Supply its SHA-256 from a trusted source. The command checks the archive
before loading the reference in a separate Python process. Use
``--oracle-python`` to select an environment with NumPy and SciPy.

.. code-block:: bash

   sft-wick reference-check run.json --oracle-sdist sft_wick-0.7.0.tar.gz \
       --oracle-sha256 "$ORACLE_SHA256" --oracle-python /path/to/oracle/bin/python

The check compares aggregate coefficients for supported declarative workflows
with constant diagonal drift, additive white or exponentially correlated
noise, and optional polynomial local drift. For a linear model, an
order-zero row is a finite-time moment. The report gives each comparison
and its status. Agreement uses relative tolerance ``1e-12`` and absolute
tolerance ``1e-14``, independently of the recorded error estimate.

An unavailable oracle or unsupported workflow returns ``unverified`` with a
reason. A numerical mismatch returns ``unverified`` and exits with status 1.
Invalid records and archive digest mismatches exit with status 2.
The archive is checked when the workflow is supported by the reference.

Describe a system and serve local queries
-----------------------------------------

``system.describe()`` gives a JSON-ready description of the signed drift,
noise, initial state and MSR conventions. ``system.to_latex()`` renders the
same description. A partial description marks callbacks and other inputs
whose equations the package cannot infer.

Start the warm workflow service in an owner-only directory:

.. code-block:: bash

   socket_dir="$(mktemp -d)"
   sft-wick serve --socket "$socket_dir/wick.sock"

Send one UTF-8 JSON-RPC 2.0 request object, terminated by a newline, per
connection. The socket checks the peer owner's UID on macOS and Linux.
The ``sweep`` and ``describe_system`` methods take a ``configuration``
object with the same fields as the YAML workflow. They also accept an
optional ``overrides`` object keyed by dotted paths. ``get_schema`` takes no
arguments. ``describe_system`` includes the configured observable's positions,
zero-based component indices and external-time convention. ``sweep``
returns the same RunRecord as the CLI.

Run records and warm requests use inline data. A YAML workflow backed by
a separate tabulated response or covariance file can use the normal CLI
outputs. The service returns results in its response and ignores
configuration output entries. Between requests it
can reuse native expansion structures and eligible R/C tables by their
content. Use ``--cache-bytes`` to set the retained cache budget or set it to
zero to disable reuse across requests.

Use the optional MCP tools
--------------------------

Install ``sft-wick[mcp]`` and configure a local MCP client to launch
``sft-wick-mcp`` over stdio. ``get_schema`` returns the workflow schema.
Pass a YAML configuration as a JSON object to ``validate_config``,
``describe_system``, ``estimate_cost``, ``expand``, ``evaluate``, or
``sweep``. Evaluation returns a RunRecord inside the tool response.
``simulate`` estimates the single-site second moment for supported scalar
linear models with additive white noise. It reports the sampling error.
The time-discretization error is unknown.

Numerical results carry an ``unverified`` status until independently checked.
Apply the verification status to the particular model, component indices,
positions and times compared.
For a workflow without coloured Gaussian noise, omit the continuous
second cumulant in ``system.cumulants``. In the grouped ``noise`` notation,
set the exponential temporal kernel's ``lam: 0`` and keep its time and
spatial scales positive.
Launch with ``--oracle-sdist`` and ``--oracle-sha256`` to enable
``reference_check``. Give it a RunRecord to obtain statuses for the totals
the pinned hierarchy can check.

Module hooks are disabled by default. On macOS and Linux, an operator can use
``--allow-modules DIRECTORY`` for trusted Python files beneath that directory.
Declare imported sibling Python files in the tool's ``source_files`` argument.
Requests with hooks run in fresh subprocesses with direct sockets denied by
the macOS sandbox or a Linux seccomp filter. Linux requires the system
``libseccomp.so.2`` library. The operator should trust these modules with local
filesystem access. Hooks require a working sandbox.

.. _python-workflow-quickstart:

Quick start: L1 (Python)
------------------------

Same workflow written in Python.  Use this when embedding in a larger
script:

.. code-block:: python

   import numpy as np
   import sft_wick as sw

   F = np.zeros((2, 2, 2))
   F[0, 1, 1] = 1.0
   F[1, 0, 1] = F[1, 1, 0] = 0.5

   system = sw.System(
       field=sw.FieldSpec("phi", n_components=2),
       linear=sw.DiagonalA(gamma=[1.0, 1.0]),
       vertices=[sw.LocalVertex("F", coupling=F)],   # bare F
       noise=sw.GaussianNoise(kappa2=sw.SeparableTranslation(
           temporal=sw.ExponentialTemporal(lam=0.05, sigma_t=0.3),
           spatial=sw.ExponentialSpatial(sigma_x=1.0),
       )),
   )

   expansion = system.expand(("phi_a(x)", "phi_b(y)"),
                             orders=[0, 2, 4])
   props = system.propagators(t_max=15.0, n_grid_t=60)

   sweep = expansion.sweep(
       props,
       positions_grid={"x": [0.0], "y": [0.0, 0.5, 1.0, 2.5]},
       t_final_grid=[1.0, 15.0],
       component_pairs=[(0, 0), (1, 1)],
   )

   print(sweep.totals())    # long-format pandas DataFrame

.. warning::

   **Every external operator needs its own spatial label.**  Write the
   equal-point correlator as ``("phi_a(x)", "phi_b(y)")`` with
   ``positions={"x": 0.0, "y": 0.0}``, *not* as
   ``("phi_a(x)", "phi_b(x)")``, which raises ``ValueError`` at
   interacting orders (order 0 is exempt).

   The label is the name of an integration/external coordinate, not the
   point itself: coincident *points* are fully supported, and every demo
   uses them.  A shared *label* is not, because the spatial contraction
   is keyed by label, so operators sharing one are collapsed without
   their distinct component-index routings.  Before 0.4.0 that produced
   a silently wrong number at interacting orders (a factor 2 in demo2's
   order-2 ``F`` channel); it is now refused.

The five headline types
-----------------------

:class:`~sft_wick.workflow.system.System`: physics spec
   Combines field, linear operator (for :math:`R`), noise (for
   :math:`C`), and vertex lists.  Methods ``expand`` and
   ``propagators`` lower to the computational layer.

:class:`~sft_wick.workflow.Expansion`: diagram-level view
   What ``compute_moment`` returned, wrapped for inspection:
   ``diagrams(order)``, ``summary()``, ``by_vertex_type(order)``.
   Also the numerical entry points ``evaluate`` (single point) and
   ``sweep`` (grid).

:class:`~sft_wick.workflow.Propagators`: cache wrapper
   Thin wrapper over :class:`~sft_wick.evaluate.PropagatorCache`.
   Pass a ``c_closed_form=`` hook to ``System.propagators`` when a
   closed-form :math:`C(n_1, t_1, n_2, t_2)` is known; it skips the
   dblquad grid build entirely.

:class:`~sft_wick.workflow.Result`, :class:`~sft_wick.workflow.SweepResult`
   Pandas-backed structured output.  ``SweepResult.totals()`` is a
   long-format DataFrame keyed by ``(x, y, t_final, a, b, order)``;
   ``SweepResult.plot(x=…, hue=…, facet_col=…)`` gives a quick
   diagnostic figure.

MSR convention
--------------

L1 applies the MSR prefactors for you:

- **Local** :math:`F^{(n)}`: multiplied by :math:`-i`
- **Non-local** :math:`\kappa^{(m)}`: multiplied by
  :math:`-i^m / m!` (e.g. :math:`+i/6` for :math:`m=3`)

So users pass **bare** tensors:

.. code-block:: python

   # CORRECT: pass the physical F, wrapper applies −i
   sw.LocalVertex("F", coupling=F)

   # WRONG: pre-multiplied, will double-apply the factor
   sw.LocalVertex("F", coupling=-1j * F)

The raw API (``compute_moment``, ``DiagramTerm.evaluate_coupling``)
does NOT apply these factors automatically.  Raw callers must pass the
pre-multiplied tensor.

Multiplicative white noise, Itô and Stratonovich
------------------------------------------------

White noise whose amplitude depends on the field is declared as the
system's :math:`\sigma^2`:

.. code-block:: python

   system = sw.System(
       field=sw.FieldSpec("phi", n_components=2),
       linear=sw.DiagonalA(gamma=[1.1, 1.1]),
       vertices=[sw.LocalVertex("F", coupling=F)],
       noise=sw.GaussianNoise(
           kappa2=...,                       # the coloured noise, if any
           sigma2=sw.MultiplicativeImpulse(
               g0=g0,                        # (N, M): the amplitude at φ = 0
               g1=g1,                        # (N, M, N): dg_ak/dφ_b
               interpretation="stratonovich",   # or "ito" (default)
           )),
   )

for the SDE

.. math::

   d\varphi_a = \bigl(\dots\bigr)\,dt
       + g_{ak}(\varphi)\,(\circ)\,dW_k , \qquad
   g_{ak}(\varphi) = g^{(0)}_{ak} + g^{(1)}_{akb}\,\varphi_b ,

with ``M`` independent Wiener processes.  The noise covariance
:math:`D(\varphi) = g(\varphi) g(\varphi)^{\mathsf T}` splits into a part
that C carries and a part that becomes vertices:

.. list-table::
   :header-rows: 1
   :widths: 12 20 30 14 12

   * - Vertex
     - Legs
     - Bare coupling
     - MSR factor
     - power of ``g1``
   * - (none)
     - (none)
     - ``D0 = g0 g0ᵀ`` → the white noise of C
     - (none)
     - 0
   * - ``G``
     - ψ ψ φ
     - ``D1_abc = g0_ak g1_bkc + g1_akc g0_bk``
     - ``1/2``
     - 1
   * - ``H``
     - ψ ψ φ φ
     - ``D2_abce = g1_akc g1_bke``
     - ``1/2``
     - 2
   * - ``B``
     - ψ
     - ``b_i = ½ g1_ikj g0_jk`` (Stratonovich)
     - ``−i``
     - 1
   * - ``L``
     - ψ φ
     - ``L_ic = ½ g1_ikj g1_jkc`` (Stratonovich)
     - ``−i``
     - 2

The MSR action carries :math:`\tfrac12 \psi_a \psi_b D_{ab}(\varphi)`, so
the two-ψ vertices take :math:`-i^2/2! = 1/2`, applied by
``System.build_coupling_values`` exactly as the :math:`-i` of a
``LocalVertex`` is.  ``interpretation='stratonovich'`` converts the SDE to
its Itô form: the extra drift
:math:`\tfrac12 \sum_{jk} g_{jk}\,\partial_j g_{ik} = b + L\varphi`
becomes the drift vertices ``B`` and ``L``, so R and C stay those of the
Itô part and every integrator that runs the Itô model runs the
Stratonovich one.  (Folding ``L`` into the linear operator would resum it,
but a generic ``L`` is not diagonal, and a dense R has no built-in
closed-form C.)  Rename the vertices
with ``vertex_names=`` and ``drift_names=`` if they collide with your own;
a vertex whose coupling is identically zero is not generated.

**Orders count vertices**, whatever power of ``g1`` a vertex carries: at
:math:`g_1^2`, ``H`` sits at order 1 and ``G`` at order 2, and under
``interpretation="stratonovich"`` also ``L`` at order 1 and the channels
labelled ``BG`` and ``B`` at order 2.  Use
``Expansion.by_vertex_type`` / ``vertex_types=`` to collect a fixed power.
A label is the set of a diagram's vertex names, sorted and concatenated, so
two ``G`` vertices are labelled ``G`` and one ``B`` with one ``G`` is
``BG``.

Under the moment target ``vertex_types=`` refuses a label no diagram at the
selected orders carries, and many vertex sets give no diagram (an odd
number of fields, a vanishing response loop), so pass the labels of the
power that ``Expansion.by_vertex_type(order)`` holds, as
``examples/demo5/white_l1_multiplicative.py`` does.

Two further properties of this spec:

* ``D0`` reaches C as a ``ConstantImpulse(D0)`` would, so the built-in
  closed form covers it (``DiagonalA`` + separable exponential κ² +
  white noise).  ``D0`` is dense in general, so pass ``diag_C=False`` to
  ``System.expand`` and to ``System.propagators``, as for any
  component-mixing white noise.
* The vertices are local, so the model is one SDE per spatial point.
  ``Expansion.evaluate`` refuses external points at different positions
  that a chain of response propagators joins: the answer would depend on
  how the noise at different points is correlated, which local vertices do
  not describe.  Distinct labels and distinct ``external_times`` at one
  position are fine.

  The L0 entry points refuse the same spelling, for any system rather than
  this noise alone (``evaluate.py::_require_one_position_per_group``): R
  carries ``δ(n − n')``, so the points an R chain joins are one spatial
  point and have one coordinate.  The other way to write such a chain is
  an observable with an external response leg, ``("phi_a(x)",
  "psi_b(y)")``, which reaches L0 with no multiplicative noise in
  sight.

A quadratic term in ``g`` is not supported; it would add vertices with two
ψ legs and three and four φ legs, and a quadratic and a cubic
noise-induced drift.

``examples/demo5/white_l1_multiplicative.py`` runs this route against an
exact reference; the YAML form is ``noise.sigma2.type: multiplicative``.

Observable convention: ``integrate_over``
-----------------------------------------

Both ``Expansion.evaluate`` and ``Expansion.sweep`` accept an
``integrate_over`` keyword:

``None`` (default)
    All external points fixed at ``t_final``: the physics 2-point
    correlator :math:`\langle \varphi(t_f)\,\varphi(t_f) \rangle`.

``"all"``
    All external times integrated over ``[t_min, t_final]``: the
    time-integrated moment
    :math:`\langle \int\!\varphi \cdot \int\!\varphi \rangle`.  Use
    for line-of-sight or weak-lensing observables.

``{"x", "y", ...}``
    Explicit subset of external-point names to integrate; the rest
    are fixed at ``t_final``.

To weight an external time, or to replace a component index by a linear
combination of components, use ``functionals`` (next section) instead.

.. _external-functionals:

Weighted legs and read-outs: ``functionals``
--------------------------------------------

``Expansion.evaluate`` and ``Expansion.sweep`` accept
``functionals={point: ExternalFunctional(...)}``.  Each entry replaces one
external leg by a :class:`~sft_wick.workflow.TimeWeight`, a
:class:`~sft_wick.workflow.Readout`, or both.  The value is

.. math::

   \sum_{a_1, \dots, a_n} \prod_{i} c_i[a_i]
   \int \prod_{i \in W} w_i(t_i)\, \mathrm{d}t_i\,
   \langle \varphi_{a_1}(x_1, t_1) \cdots \varphi_{a_n}(x_n, t_n) \rangle,

where :math:`W` is the set of legs with a time weight and :math:`c_i` are
the read-out coefficients.  Each weighted leg has its own time, integrated
over its support within ``[t_min, t_final]``, and the weight is not
normalised.  A leg without a time weight stays at its time in
``external_times``, or at ``t_final``.  With read-outs, every operator has
one, the sum runs over all component tuples, and the result has no
component columns.  Without read-outs there is no sum: the component
arguments choose one tuple, as before.

:class:`~sft_wick.uq.MomentEstimator` uses its ``time_weight`` differently:
the weight is evaluated at one window time ``t``, leg ``i`` sits at
``t + lags[i]``, and the integral over ``t`` is divided by the window length,
or is the value at ``t`` when the window's endpoints coincide.

With ``system`` from `Quick start: L1 (Python)`_:

.. code-block:: python

   from sft_wick.workflow import ExternalFunctional, Readout, TimeWeight

   def tent(t):                      # t: absolute times inside the support
       return np.minimum(t - 0.4, 2.0 - t)

   functionals = {
       "x": ExternalFunctional(
           time_weight=TimeWeight(tent, support=(0.4, 2.0),
                                  breakpoints=(1.2,), t_final="any"),
           readout=Readout((1.0, 0.5)),
       ),
       "y": ExternalFunctional(readout=Readout((0.3, 1.0))),
   }

   expansion = system.expand(("phi_a(x)", "phi_b(y)"), orders=[0, 2])
   props = system.propagators(t_max=2.0, n_grid_t=40)
   sweep = expansion.sweep(
       props,
       positions_grid={"x": [0.0], "y": [0.0, 0.5]},
       t_final_grid=[1.5, 2.0],
       functionals=functionals,
       method="gauss_legendre", n_gauss=8, gl_error=True,
   )
   print(sweep.totals())             # columns x, y, t_final, order, value, ...
   print(sweep.readout)              # {'x': (1.0, 0.5), 'y': (0.3, 1.0)}

Each diagram gives one row, and ``value`` is its read-out.  ``Result``
from ``Expansion.evaluate`` has ``component_pair=()`` and the same
``readout`` field.  ``TimeWeight()`` is the weight 1:
``functionals={"x": ExternalFunctional(time_weight=TimeWeight())}`` gives
the values of ``integrate_over=["x"]``.

The weight function
~~~~~~~~~~~~~~~~~~~

The function receives a new one-dimensional ``float64`` array of absolute
times inside the support.  It returns an array of the same shape with
finite real values; booleans, complex values, object arrays, another shape,
NaN and Inf raise.  Each value must depend on its own time alone, since the
number and the sizes of the calls are not specified.  With ``n_jobs > 1``
the function must pickle with cloudpickle.  Split a complex weight into its
real and imaginary parts and run each as its own weight.  A constant weight
is a number, ``TimeWeight(0.5)``.

Support and breakpoints
~~~~~~~~~~~~~~~~~~~~~~~

``support=(start, stop)`` takes two finite numbers with ``start < stop``.
Outside it the weight is 0 and is not called.  A weighted leg of a system
with ``t_min = -inf`` needs a support.

``breakpoints`` are the times at which the weight jumps or has a kink.
Gauss-Legendre and ``nquad`` cut the leg's time there and at the ends of
the support; QMC does not cut.  Breakpoints change the accuracy, not the
quantity.  A piece between two cuts that differ by rounding only (at most 8
rounding steps and 1e-12 of the time's range, such as 0.3 and 0.1 + 0.2) is
left out.  A wider piece that is still too narrow to resolve makes
``n_gauss="auto"`` raise, and with delayed vertices also fixed
Gauss-Legendre and ``nquad``.  This happens when a cut is computed on the
scale of the window (``t_final - 98.9`` against 1.1), or when the causal
range of a time is short.  Write the cut on its own scale.  Without delayed
vertices a fixed node count also avoids the error.

QMC samples the whole window, and the support does not move the samples.
With a support much narrower than the window few samples fall inside it,
and with none the result is 0 with error 0.  Use Gauss-Legendre for a
narrow support.

End times
~~~~~~~~~

The package cannot tell whether a weight function depends on ``t_final``;
a lensing kernel depends on the distance of the source.  ``t_final`` of
``TimeWeight`` says which end times the function is written for:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``t_final``
     - Rule
   * - ``None`` (default)
     - A call with one end time only.  A sweep with several values of
       ``t_final_grid`` raises and asks for this field.
   * - a number
     - That end time only, compared exactly.  Any other value in the grid
       raises.
   * - ``"any"``
     - The same function at every end time.

A constant weight ignores the field.  The sweep checks every ``t_final``
before it integrates any grid point or calls a weight.

Rules
~~~~~

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Case
     - Result
   * - ``integrate_over`` given as well
     - Raises.  Write a uniform weight as ``TimeWeight()``.
   * - A key that is not a point of the observable
     - Raises and lists the points.
   * - Two operators at one point
     - Raises at every order: the two legs would share one time.
   * - A weighted leg also in ``external_times`` (``external_times_grid``
       of a sweep)
     - Raises.
   * - Read-outs on some operators only
     - Raises.  To select one component, write a unit vector.
   * - Read-outs with ``component_pair``, ``component_pairs`` or
       ``component_tuples``
     - Raises.
   * - Read-outs and two operators with one component letter
       (``phi_a(x)``, ``phi_a(y)``)
     - Raises, since a shared letter is one index.  A field with one
       component is exempt.
   * - Coefficients
     - One per component, finite and real; booleans raise.

A weighted leg whose domain is empty, a read-out whose coefficients are all
zero, or the constant weight 0 gives exactly 0.  Each diagram then has
``value`` 0 and ``error`` 0, ``error_kind`` is ``exact_zero`` where the rows
have that column, and no weight, R, C or coupling is evaluated.  A weight function that is zero everywhere
cannot be known in advance: fixed Gauss-Legendre and QMC return 0, and
``n_gauss="auto"`` raises its usual error.

Errors and methods
~~~~~~~~~~~~~~~~~~

The read-out and the weights multiply each sample before the integrator
sums it, so ``error`` is the error of the read-out value: the batch error of
QMC, the standard error over ``qmc_replicas``, the difference to four more
nodes under ``gl_error=True``, and SciPy's estimate under ``nquad``.

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Path
     - Time weights only
     - With read-outs
   * - fixed-node Gauss-Legendre, ``gl_error=True``
     - yes
     - yes
   * - ``qmc_vectorized``, ``qmc_scalar``, ``qmc``, ``qmc_replicas``,
       ``qmc_heavy_tail``
     - yes
     - yes
   * - ``nquad``
     - yes, as without weights
     - yes, as without weights
   * - ``contraction_backend`` (all three), loky ``n_jobs``,
       ``reuse_integrands``
     - yes
     - yes
   * - ``n_gauss="auto"``
     - yes, within the limits below
     - raises
   * - ``gl_error="enhanced"``, ``method="exact"``, ``RateGradedGL``,
       ``executor="threads"``
     - raises
     - raises

``n_gauss="auto"`` with read-outs raises because the component tuples can
cancel, and its rounding budget does not cover that sum.  With time weights
it checks its answer on a full grid within a budget of 24 million nodes, so
four weighted or integrated times at once exceed it (an order-2 diagram
with both legs of a two-point observable weighted) and raise.  Breakpoints
on two legs exceed it at about 90 pieces, and in three dimensions one
breakpoint can.  A looser ``gl_tol`` does not help; use a fixed node count.

Each evaluation builds the coefficients of all its diagrams and component
tuples in one process before it integrates them, so the diagram-level
``n_jobs`` (``evaluate_n_jobs`` of a sweep, ``expand.n_jobs`` in YAML) does
not speed up that step.  With ``reuse_integrands`` the sweep builds them
once, in the calling process.  For a dense model at order 4 the build can
take minutes.

``System.sensitivity`` and ``Expansion.covariance`` refuse ``functionals``
other than ``None``.
``sft_wick.ext.certified``, the WickIR evaluator, the JAX lowering and
``MomentPolynomial.from_system`` have no such argument.
``MomentPolynomial.from_result`` accepts a ``Result`` evaluated with
``functionals``.  Its ``provenance`` records the read-out but not the time
weights, so pass those in its ``provenance`` argument.

In YAML
~~~~~~~

The same sweep in a config file, with ``tent`` in ``window.py`` beside it:

.. code-block:: yaml

   sweep:
     positions_grid: {x: [0.0], y: [0.0, 0.5]}
     t_final_grid: [1.5, 2.0]
     method: gauss_legendre
     n_gauss: 8
     gl_error: true
     functionals:
       x:
         time_weight:
           weight_module: ./window.py   # or weight: 0.5
           weight_attr: tent            # default 'weight'
           support: [0.4, 2.0]
           breakpoints: [1.2]
           t_final: any                 # a number, any, or omitted
         readout: [1.0, 0.5]
       y:
         readout: [0.3, 1.0]

The keys map onto the Python types one for one.  ``weight_module`` follows
the rules of ``gamma_module``: the path is relative to the YAML file, and
the module is registered for cloudpickle.  ``time_weight: {}`` is the weight
1; ``time_weight: null`` and ``readout: null`` raise, because YAML reads an
empty ``time_weight:`` as null.  With read-outs leave out
``component_tuples``; without them give it as before.  Errors name the full
path, such as ``sweep.functionals.x.time_weight.breakpoints[1]``.
``--override`` reaches every key under ``sweep.functionals``, one list
entry at a time (``sweep.functionals.x.readout[1]=0.2``).

``--dry-run`` reports the number of component tuples a read-out sums, and
under ``gauss_legendre`` with breakpoints the number of Gauss-Legendre
pieces at the benchmark point with and without them.  A run record
snapshots ``weight_module`` like the other module hooks.  The WickIR digest
holds the weighted legs but not the weights or coefficients, so the
configuration digest is what tells a weighted run from an unweighted one.
``sft-wick verify`` replays such records.  ``sft-wick serve`` refuses
``weight_module`` as it refuses every module hook.  ``sft-wick
reference-check`` and the MCP ``simulate`` tool report a workflow with
``functionals`` as unverified, and the MCP ``expand`` tool refuses it.

Time-dependent linear operator
------------------------------

:class:`~sft_wick.workflow.specs.DiagonalA` accepts a static scalar or
zero-dimensional array for a common rate, and a sequence for per-component
rates. Pointwise response and covariance evaluation requires exactly
representable binary64 static rates. For time-dependent rates, pass a
callable ``γ(t) → np.ndarray(shape=(N,))``:

.. code-block:: python

   # Time-dependent γ (e.g. cosmological expansion rate)
   system = sw.System(
       field=sw.FieldSpec("phi", n_components=1),
       linear=sw.DiagonalA(
           gamma=lambda t: np.array([1.0 + 0.1 * np.sin(t)]),
           t_max_cache=20.0, n_grid_cache=400,
       ),
       ...
   )

Internally the wrapper pre-computes
:math:`\Gamma_a(t) = \int_{t_c}^t \gamma_a(\tau) d\tau` on a grid from
:math:`t_c` = ``t_min_cache`` (default 0; ``System`` extends it down to
its ``t_min``) to ``t_max_cache`` (default 100) and caches it as a cubic
spline for O(1) R lookups; ``System.propagators`` refuses a ``t_max``
above ``t_max_cache``, and an R read past either end of the spline is
refused (:ref:`table-limits`).  Scalar closed-form
``R(t_1, t_2)`` callables that the spline-cache lowering cannot
express are supported via :class:`~sft_wick.workflow.ExplicitR`.
From YAML this is the ``linear.type: explicit`` route::

   system:
     linear:
       type: explicit
       R_time_module: ./R_time.py     # exports R_time(t1, t2)
       R_time_attr:   R_time           # default 'R_time'
       iso_R:         true             # true: a scalar R; false: an (N, N) matrix
       R_time_vectorized: false        # true: R_time also accepts arrays

With ``R_time_vectorized: true`` the callable must also accept two arrays
of shape ``(n,)`` and return shape ``(n,)`` (scalar R) or ``(n, N, N)``.
The batched integrators (``gauss_legendre``, ``qmc_vectorized``) then call
it once per batch of causal time pairs.  Without the flag they call it once
per distinct causal pair, which on a tensor-product grid can dominate the
run time when the callable is expensive (a spline, a numerical solve).  The
callable must still accept two floats: the C quadrature and the scalar
integrators call it that way.  It is called once on arrays at load time and
compared with its scalar calls.  The built-in R of ``type: diagonal`` is
vectorised already.

The module is loaded at config-parse time and registered for
cross-process by-value serialisation, so the explicit-R callable
composes cleanly with ``propagators.n_jobs > 1``,
``expand.n_jobs > 1``, and ``sweep.n_jobs > 1`` (same machinery
``c_closed_form_module`` and ``coupling_module`` use).

``iso_R: false`` declares a matrix-valued R, the response of a dense
drift: a time-ordered matrix exponential rather than a per-component
decay.  At load time the callable is called once at a causal and once at
an acausal time pair inside ``[t_min, t_max]``: the value must have the
declared shape.  It need not vanish for ``t1 < t2``, since the integrators
apply Θ.  A dense R needs three
more settings, because C is then dense too: ``expand.diag_R: false`` and
``expand.diag_C: false`` (``System.expand`` refuses the diagonal
simplifications when R or C has off-diagonal entries), and
``propagators.diag_C: false``, so the tables hold every ``C_ab``.  Every
``sweep.method`` evaluates a matrix R.

Tabulated scalar response
~~~~~~~~~~~~~~~~~~~~~~~~~

Use :class:`~sft_wick.workflow.specs.TabulatedR` as ``System.linear`` when a
positive, one-dimensional amplitude determines the retarded response. For
example, ``sw.TabulatedR(time_nodes, amplitudes)`` interpolates the log of
the amplitude against log time. It evaluates the squared ratio of the
earlier to the later amplitude and returns zero at equal or reversed times.
The callable accepts scalar times and broadcastable arrays.

The spec copies the input table and exposes its SHA-256 ``digest``. To
change the data, construct a new spec such as
``sw.TabulatedR(linear.t_grid, updated_amplitudes)``. A ``cache_path`` can
reuse the R and C tables when the noise is also a native separable spec
and C uses the built-in calculation.

Tabulated covariance
~~~~~~~~~~~~~~~~~~~~

Pass ``c_closed_form=sw.TabulatedC(time_nodes, covariance)`` to
``System.propagators`` to look up a complete, time-only C directly.
Supply ``(n, n)`` samples for a scalar field or ``(n, n, N, N)`` for
components, with symmetry under simultaneous time and component exchange. The grid must
cover the integration interval. Set ``diag_C=False`` in both expansion
and propagator construction when the covariance mixes components.

:class:`~sft_wick.workflow._tabulated_covariance.TabulatedC` stores the
equal-time blocks separately. It interpolates them linearly and uses
triangular interpolation in time-diagonal cells. The table includes any
initial covariance. For a native response and noise, ``cache_path``
reuses the lookup by the content digest of the table.

YAML input files
^^^^^^^^^^^^^^^^

In a workflow YAML file, select the response and covariance with these
settings::

   system:
     linear:
       type: tabulated
       path: tables/response.npz
       method: log_cubic
   propagators:
     t_max: 2.0
     c_table:
       path: tables/covariance.npz
       method: linear

Both input paths are relative to the YAML file. In each NPZ archive,
``t_grid`` holds the time nodes and ``values`` holds the response's
one-dimensional amplitude or the sampled covariance blocks. For example,
``np.savez(path, t_grid=times, values=samples)`` writes either table.
Each config load reads a single snapshot of the two arrays.

The covariance table selects direct lookup. Use it with the default
``c_closed_form: auto`` and no C module. Set ``propagators.diag_C: false``
for cross-component covariance. The CLI reports the resolved input paths
under ``validate --print-resolved``.

Dynamic coupling (spacetime-dependent κ^(m))
--------------------------------------------

For non-local vertices whose coupling tensor depends on the sample
points, pass a callable to
:class:`~sft_wick.workflow.NonLocalVertex`. Two equivalent contracts
are supported.

**Per-sample contract** (default, simplest to write)::

   def k3_coupling(n_list, t_list):
       """``n_list``, ``t_list`` are length-m sequences (one entry
       per ψ-leg).  Return a shape ``(N,)*3`` tensor."""
       ...

   system = sw.System(
       ...,
       nonlocal_vertices=[
           sw.NonLocalVertex("K", order=3, coupling=k3_coupling),
       ],
   )

The runtime calls ``k3_coupling`` for every integration point (a
QMC sample or a Gauss-Legendre node) and leg order (see *Leg
order* below).

**Vectorised contract** (opt-in, fast for heavy callables)::

   def k3_coupling(n_2d, t_2d):
       """``n_2d``, ``t_2d`` are shape ``(m, n_samples)`` arrays.
       Return a tensor of shape ``(n_samples,) + (N,)*3``."""
       ...

   sw.NonLocalVertex(
       "K", order=3, coupling=k3_coupling, coupling_vectorized=True,
   )

With the batched integrators (``method='qmc_vectorized'`` or
``'gauss_legendre'``), the runtime calls ``k3_coupling`` once per
integrand and leg order,
amortising the callable's overhead across all samples. This is the
right form when the function does heavy work that vectorises well
(special functions, ufuncs, BLAS).  For cheap functions
(`numpy.exp` of a few scalars) the per-sample contract has lower
total overhead.
Under the scalar QMC loop (``method='qmc_scalar'``, and ``'qmc'``
when :func:`~sft_wick.evaluate.integrate_moment` selects that loop),
the runtime calls ``k3_coupling`` once per QMC sample and leg order,
as a batch of one (``n_samples = 1``).  ``method='nquad'`` does the
same at every point its adaptive quadrature visits; it refused a
callable coupling up to 0.5.0.

The static fast path is used automatically when no callable is
passed.  The batched integrators call
:meth:`~sft_wick.evaluate.DynamicCouplingPromise.evaluate_at_batch`
and the scalar QMC loop calls
:meth:`~sft_wick.evaluate.DynamicCouplingPromise.evaluate_at`; both
dispatch per symbol on the ``vectorized`` flag, so
mixing both contracts on different symbols within the same diagram
is supported.

**Leg order.**  Axis ``l`` of the returned tensor belongs to the leg
at ``n_list[l]``, ``t_list[l]``.  A diagram sums the vertex over every
assignment of its legs to the fields they contract with.  Each term
calls the callable with its own leg order, so the callable is evaluated
once per distinct leg order in the diagram (at most ``m!``) and needs
no permutation symmetry of its own.

**Several copies of one vertex.**  At order ``n >= 2`` a diagram can
hold two or more copies of the same vertex, at different points, and
its coupling sum also routes the legs of the copies between them.  Each
``(copy, leg order)`` is evaluated at its own points, so the callable is
called once per distinct leg tuple in the diagram.  Up to 0.5.0 a
callable at more than one set of points was refused.

**Local vertices.**  A :class:`~sft_wick.workflow.LocalVertex` takes the
same two contracts for a spacetime-dependent ``F^(n)(x, t)``; the vertex
has a single point, so ``n_list`` and ``t_list`` have length 1
(``(1, n_samples)`` under ``coupling_vectorized=True``) and the returned
tensor has shape ``(N,)*n``::

   sw.LocalVertex("F", coupling=f_of_x_t, rank=3)

``rank`` is required for a callable, because the number of legs cannot
be read off one; it is checked against the tensor when a tensor is
passed.
The MSR factor ``-i`` is applied to the callable's output, as it is to a
tensor.

.. note::

   With scalar positions, ``n_list`` has shape ``(m,)`` and ``n_2d``
   has shape ``(m, n_samples)``.  With d-dim vector positions they
   gain a trailing axis, ``(m, d)`` and ``(m, n_samples, d)``; the
   shapes of ``t_list`` and ``t_2d`` do not change.

Grouped interactions and fixed delays
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A :class:`~sft_wick.workflow.GroupedVertex` gives each ordered field slot
a group ID. With ``group_mode="spacetime"``, the slots in a group share
one position and one time. With ``group_mode="time"``, they share a time
and keep their own positions. Without a lag between groups, each group
has its own integration time.

For the drift coefficient of :math:`b x(t-\tau)^2`, the response slot
is at time :math:`t` and both physical slots are at :math:`t-\tau`.
The following YAML uses :math:`b=1` and :math:`\tau=0.31`. All field
times start at the system's ``t_min``, giving zero prehistory.

.. code-block:: yaml

   system:
     # ... field, linear and noise specifications ...
     grouped_vertices:
       - name: F
         fields: [psi, phi, phi]
         coupling: [[[1.0]]]
         leg_groups: [0, 1, 1]
         group_lags: [[1, 0, 0.31]]

The first two entries in a lag are the delayed and anchor group IDs.
A coupling tensor has one component axis per field slot, in the given
order. A callable loaded with ``coupling_module`` receives
``(positions, times)`` in group-ID order for spacetime groups, or slot
order for time-only groups. Its output follows the same component-axis
order as a static tensor. The spec supplies the response phase and
factorial.

For a zero-mean Gaussian scalar rate multiplying :math:`Gx`,
:func:`~sft_wick.workflow.ColouredMultiplicativeNoise` constructs two
spacetime groups with field slots :math:`(\psi,\phi)(\psi,\phi)`.
The covariance callable receives the positions and times of those two
groups and returns one covariance. The example gives a Gaussian
correlation time scale of 0.33 and a scalar amplitude of one.

.. code-block:: python

   import numpy as np
   import sft_wick as sw

   def covariance(positions, times):
       return np.exp(-0.5 * ((times[0] - times[1]) / 0.33)**2)

   rate = sw.ColouredMultiplicativeNoise(covariance, g=1.0)
   system = sw.System(field=field, linear=linear, noise=noise, grouped_vertices=[rate])

Each insertion carries the factor :math:`+\tfrac12 G\otimes G`.
Orders zero, one and two in this vertex give the constant, quadratic and
quartic coefficients in the amplitude. A square matrix ``g`` specifies
one shared rate acting on several components. An expansion with grouped
physical slots requires zero initial mean. Use ``method="gauss_legendre"``
for a fixed delay or a callable coloured covariance. The exact backend
requires unshifted integration times and static vertex couplings.
Distinct lags must give distinguishable floating-point times over the
integration interval. If two lagged times round to the same value,
express the times relative to a nearby origin before converting them to floats.

Equal-time (single-shell) cumulants
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The default :class:`~sft_wick.workflow.NonLocalVertex` contract treats
the vertex's coupling as the **full cross-spacetime** cumulant
``κ^(m)(z_1, …, z_m)`` and integrates over ``m`` independent
``(n, λ)`` arguments, the literal MSR action
``W^(m)[ψ] = (1/m!) ∫ dz_1 … dz_m  ψ(z_1) … ψ(z_m) κ^(m)``.

Many applications (especially cosmological structure / lensing in the
single-shell / Limber-like regime) only have an **equal-shell** or
**equal-time** cumulant available, e.g. the equal-shell bispectrum
``ζ_eq(γ_12, γ_23, γ_31; λ)`` from a CCL-like pipeline.  The
action-level relation between the two is::

   κ^(m)(z_1, ..., z_m)  ≈  δ(λ_1 − λ_2) · ... · δ(λ_{m−1} − λ_m)
                              · κ_eq(n_1, ..., n_m;  λ)

Passing ``ζ_eq`` as the ``coupling`` callable *without* declaring the
δ-structure makes sft-wick sweep ``m`` independent times over
``[t_min, t_final]``, contributing a spurious
``(t_final − t_min)^(m−1)`` factor of integration measure.  The answer
is then wrong by orders of magnitude.

Use ``equal_time=True`` to declare the equal-time / single-shell
form::

   sw.NonLocalVertex(
       "K", order=3, coupling=k3_equal_shell_callable,
       equal_time=True,
   )

When set, sft-wick

* collapses the ``m`` time-integration legs of this vertex into a
  **single** integration variable (one ``∫dλ_K`` covering all ``m``
  ψ-legs of one vertex insertion);
* keeps the ``m`` spatial legs independent: the callable still
  receives ``m`` distinct positions, because ``ζ_eq`` is a function
  of ``m`` independent angular coordinates;
* fills the callable's ``t_list`` with the *same* time value
  replicated ``m`` times.

YAML form::

   nonlocal_vertices:
     - name: K
       order: 3
       coupling_module: kappa3_callable.py
       coupling_attr: coupling_fn
       coupling_vectorized: false
       equal_time: true

Propagator topology, R / C wiring, direction groups, and the response
phase are all unchanged by ``equal_time``; only the time-integration
Jacobian and the per-leg ``t_list`` payload differ.

When NOT to use ``equal_time``: if your callable returns the genuine
cross-spacetime cumulant ``κ^(m)(z_1, …, z_m)`` (e.g. an unequal-time
matter bispectrum with explicit linear-growth scaling
``D(λ_1) D(λ_2) D(λ_3)`` and a stationary template), keep
``equal_time=False`` (the default).  Otherwise the ``m`` independent
``λ`` integrations that the cross-spacetime form requires would be
collapsed.

Already-R-contracted vertices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The default :class:`~sft_wick.workflow.NonLocalVertex` returns the
**bare** ``κ^(m)`` at the m leg points and lets sft-wick handle every
R-propagator that lands on a leg via the Wick contraction. For
**narrow-kernel** ``κ^(m)`` (canonical case: canoes' squeezed κ³ at
``ℓ_max → ∞``, with diagonal width ``Δχ ~ χ_max / ℓ_max``), the m
leg-time integrations on the causal simplex demand prohibitively
many quadrature nodes. The identity used is

.. math::

   \kappa^{(m)}_R(\gamma; z_1', \ldots, z_m')
       \;:=\; \int dz_1 \cdots dz_m \,
                \prod_{i=1}^m R(z_i', z_i) \,
                \kappa^{(m)}(\gamma; z_1, \ldots, z_m),

i.e. **fold the m R-propagators on the κ legs into the coupling
callable itself**. Pass ``already_R_contracted=True`` and supply a
callable that returns ``κ^(m)_R`` (the partner-time R-contracted
form) instead of the bare ``κ^(m)``::

   sw.NonLocalVertex(
       "K", order=3, coupling=k3_R_callable,
       already_R_contracted=True,
   )

When set, sft-wick

* tags the m R-propagators attached to this vertex's ψ legs as
  **absorbed**: they remain in the diagram graph (so direction
  groups continue to identify the leg with its partner) but
  contribute a factor of **1** instead of the usual ``R_time`` value;
* aliases each leg's time onto its Wick partner's time via the
  existing ``equal_time_aliases`` machinery, so the m leg-time
  integration variables drop out of the simplex;
* feeds the callable ``(n_list, t_list)`` where the entries are now
  the **partner (outer) spacetime points** ``(z_1', …, z_m')``,
  not the leg's own ``(z_1, …, z_m)``.

The dimensionality of the diagram-side integration drops by ``m`` per
R-contracted vertex (e.g. an order-2 F+K diagram on a 4-D simplex
becomes 1-D after absorption). The surviving integrand is also
smoother: the narrow-kernel peak has been folded into the (presumably
smooth) ``κ^(m)_R``, so Gauss-Legendre converges exponentially with far
fewer nodes.

YAML form::

   nonlocal_vertices:
     - name: K
       order: 3
       coupling_module: kappa3_R_callable.py
       coupling_attr: coupling_fn
       coupling_vectorized: false
       already_R_contracted: true

The same flag is also exposed at the **L0 surface** as
``Vertex(fields=[psi]*m, coupling='K', local=False,
already_R_contracted=True)`` for users driving
:func:`~sft_wick.perturbation.compute_moment` /
:func:`~sft_wick.evaluate.integrate_moment` directly.  See
:doc:`vertices_and_actions` → *Non-local vertex flags* for the L0
ergonomics.

Building the R-contracted callable
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For validation, sft-wick ships a brute-force wrapper that turns a raw
``κ^(m)`` callable + an R kernel into a numerical ``κ^(m)_R`` via
tensor-product trapezoid on a user-supplied χ-grid::

   from sft_wick import build_R_contracted_callable

   k3_R = build_R_contracted_callable(
       raw_coupling_fn=raw_k3,
       R_time=R_kernel,
       chi_grid=np.linspace(0.0, t_max, n_chi),
       order=3,
       n_components=N,
       causal=True,        # use causal Heaviside on R
   )

This is slow (O(n_chi^m) raw-callable evaluations per outer point).
Use it to validate the dispatch against a known raw kernel.
**For production work, supply an analytical / pre-tabulated**
``κ^(m)_R`` **callable**, e.g. canoes' FFTlog-of-W chain.

Compatibility:

* ``already_R_contracted=True`` rejects ``equal_time=True`` at
  construction: the R-contracted callable has already integrated over
  its leg coordinates.
* All existing knobs (``coupling_vectorized``, MSR factor, response
  phase, diagonal / isotropic simplification) work unchanged.
* The dispatch is **mathematically equivalent** to the raw path when
  both pipelines receive analytically-equivalent inputs, locked at
  machine precision (``rtol=1e-12``, observed ``rel_diff ≈ 1.8e-15``)
  by the constant-κ³ equivalence test in
  ``tests/test_R_contracted_vertex.py``. The two paths are **not
  bit-identical**: raw integrates the diagram on a higher-dimensional
  causal simplex (m extra leg-time variables per absorbed vertex), so
  the floating-point sums use different node sets and the last few
  bits of float64 necessarily differ. Convergence under refinement
  (e.g. demo2 FK at ``n_gauss=16``: ``rel_diff ≈ 7e-4``) confirms the
  dispatch on real spacetime-dependent κ³; see
  ``docs/notes/R_contracted_nonlocal_vertex.md`` §4.1.

Design details and the equivalence-validation evidence on demo2 FK
live at ``docs/notes/R_contracted_nonlocal_vertex.md``.

.. _declaring-kinks:

Declaring kinks
~~~~~~~~~~~~~~~

Tensor-product Gauss-Legendre converges exponentially on an integrand
that is smooth on the causal simplex, and as ``n^-2`` on one with a kink
(a jump in the first derivative) inside it; adaptive ``nquad`` stops short
of its tolerance along a kink.  ``method='gauss_legendre'`` and
``method='nquad'`` therefore split the time domain where two times that the
causal structure leaves unordered cross and the integrand is kinked there.
Each consistent order of such pairs is integrated as its own causal
sub-simplex, the split repeats inside each piece until no pair is left, and
the pieces are added.  Three kinds of pair are split:

* two parents of one time variable (a vertex with several ψ legs at one
  time), whose upper bound ``min(parents)`` changes branch where they
  cross; found from the diagram;
* the two ends of a C propagator when C is kinked on its time diagonal:
  white noise (``GaussianNoise(sigma2=...)``) and a κ² with a ``|Δt|`` cusp
  (the exponential/OU kernel, a damped cosine, any callable the kernel
  probe finds cusped, since ``C = ∫∫ R κ² R`` inherits the cusp in its
  third derivative) are found from the model.  A cache that computes its
  own C (``spectral_cache``) declares it with ``has_diagonal_kink``, and so
  can a closed-form C callable, which replaces the model: ``True`` and
  ``False`` are both trusted.  A closed-form C that sets nothing is split on
  a model with ``sigma2``, and otherwise probed at the times and points of
  the diagram, for a jump in its first, second or third derivative across
  ``t1 = t2`` and for a smooth C too narrow across the diagonal for a
  32-node rule, at any width of a ridge on the diagonal.  The probe costs
  up to 780 samples for two free clocks. For a fixed clock, it samples the
  actual fixed ordinate over the interval accessible to the other leg.
  Results are cached by interval, fixed ordinate, moving axis and spatial
  positions. Parallel diagram workers receive the parent cache's decisions.
  Setting ``has_diagonal_kink`` skips the probe.  A callable that raises on it is split.  It
  does not see a cusp below about 1e-6 of the size of C on a C of order-one
  curvature over the range, a pulse of noise narrower than about 1e-3 of the
  range that lies between its five times, or a feature that vanishes on the
  diagonal and is narrower than about 1e-4 of the range;
* two time arguments of a coupling callable that declares
  ``has_coincident_time_kinks = True``, meaning that it is kinked wherever
  two of its time arguments coincide, for example through a ``min`` over
  them. Without a declaration the deterministic integrators probe each
  accessible pair at the actual leg positions and warn when they add a cut.
  They compare finite differences on both sides of the crossing at a sequence
  of smaller steps. Other pinned times, aliases and fixed delays are preserved.
  The probe samples each feasible ordering of all leg clocks on the
  coincidence plane until it detects a jump. Its interior samples span every
  free clock direction, including those of companions on the same side of
  the tie. For a free tied clock, 16 evenly spaced interior times cover its
  accessible interval in each ordering. A window wider than one eighth of
  this interval contains at least two of those times. The samples also
  include its midpoint and are paired under time reversal. It reads up to five tensor rows
  per stencil in batches bounded by ``gl_chunk_size``. Above 256 feasible
  orderings per pair it requests a declaration. A failing callback or a time
  origin too large to resolve three consecutive steps raises an error naming
  the pair. A closed-form C with an unresolved clock stencil uses a diagonal cut.
  Set the attribute to ``False`` for a known smooth coupling. Finite sampling
  can miss a weak jump or one active only in a small part of the plane.

Each of the three can also put the kink between an integration time and an
external point pinned at its own time (``external_times``, or ``t_final``
when the externals sit at different times).  A constant is not an ordering
between two variables, so that one is not a pair: the variable's range
``[t_min, min(parents)]`` is cut in two, ``[t*, min(parents)]`` and
``[t_min, min(t*, parents)]``, and the cut is carried to the variables the
orderings put on the same side of it.  With every external at one time the
crossing is the boundary of the domain and no cut is made, so only unequal
external times pay for it.

Splitting one kink can expose another: a piece bounds a variable by
``min(parents, t*)``, which is kinked where a parent crosses ``t*``, so the
parent takes the same cut.  The split therefore repeats until no pair and
no cut is left.

Declare a known kink on the callable to skip numerical probing, for example
as a class attribute of a frozen dataclass::

   @dataclass(frozen=True)
   class RawKappa3:
       """κ³ of exponential pulses; depends on min(t_list)."""
       rates: tuple
       has_coincident_time_kinks = True

       def __call__(self, n_list, t_list):
           ...

Which time arguments are paired depends on the vertex:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - vertex
     - time arguments paired
   * - raw (the default)
     - its own leg times
   * - ``already_R_contracted=True``
     - the partner times its legs alias onto
   * - ``equal_time=True``
     - none: the legs share one time

The attribute is read through the MSR factor wrapper and through any
wrapper that sets ``__wrapped__``, so it works at L1, from YAML
(``coupling_module``) and at L0.  Declaring a kink that is not there costs
time, not accuracy.  ``gauss_legendre`` and ``nquad`` both split at a
declared kink; ``qmc_vectorized`` does not (see the decision matrix
below).

The cost is one integration per consistent order: 2 for one pair, up to
``k!`` for ``k`` mutually unordered times.  Measured on demo 4
(``examples/demo4/README.md``), exponential pulses, against exact
references (maximum relative difference over the component tuples):

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - channel
     - not split, 16 / 32 nodes
     - split, 12 / 16 nodes
     - pieces
   * - raw κ³, 3-point function
     - 5.7e-2 / 1.5e-2
     - 2.2e-14 / 2.2e-14
     - 6
   * - R-contracted κ⁴, FFK4 of ``⟨φ_a φ_b⟩``
     - 4.3e-8 / 7.4e-10
     - 2.6e-15 / 6.3e-15
     - 2, in the diagrams where two F times are partners

The cut at a fixed external time costs one more integration per cut.  The
worst case measured is demo 4's raw exponential 3-point function at
external times (1.7, 1.2, 0.6), where three leg times are each cut against
three distinct external times: 25 pieces per diagram, against 7 for the
leg-order split alone, and 4.8e-15 at 16 nodes where it was 1.4e-3 (2.1e-4
at 64).
Demo 6's ``F F`` channel at two external times takes 2.0 pieces per
diagram, demo 7's two-time channel 2.9, demo 8's oscillator channels 2.88
against 1.38.

An external time swept by ``integrate_over`` is drawn before every internal
variable, so it pairs like an integration variable: a kink against one is
ordered, not cut.  Two swept externals are not a pair (their relative order
comes from the causal structure alone).

Limits:

* The declaration covers kinks where two time arguments coincide, not a
  kink along another curve.
* QMC is not split.  At equal cost the split did not reduce the error for
  2^10 to 2^16 samples: on demo 4's raw kernel (6 pieces) it was 4 to 10
  times larger, and on demo 5's white-noise channel (2 pieces) it was
  larger up to 2^14 samples and 3.8 times smaller at 2^16.

d-dim spatial coordinates
-------------------------

Static (constant-tensor) couplings combined with translation- or
rotation-invariant noise accept arbitrary-dimensional position
vectors:

.. code-block:: python

   r = 0.7
   exp.evaluate(
       props,
       positions={
           "x": np.array([0.0, 0.0, 0.0]),
           "y": np.array([r, 0.0, 0.0]),
       },
       t_final=1.0,
       component_pair=(0, 0),
       orders=[0, 2],
       integrate_over="all",
   )

* **translation**: the wrapper reduces the input to ``r = ||x1 -
  x2||`` (Euclidean norm), so the cache shape stays
  ``(s, u, r)``, with ``s = min(t1,t2)`` and ``u = abs(t1-t2)``,
  3-D regardless of the ambient dimension.
* **rotation**: ``_rotation_cos(n1, n2)`` works on unit vectors of
  any dimension (it only uses ``np.dot`` and ``np.linalg.norm``).
* **general**: lazy mode supports d-dim via dict-keyed memoisation
  (2-D ``(s, u)`` splines per distinct ``(x1, x2)`` pair, retaining
  both time orders). The
  full-grid path raises ``NotImplementedError`` because a d-dim grid
  would inflate the spline to ``(2 + 2d)``-D, with ``n_grid_x **
  (2d)`` build calls.

.. _driving-cumulants:

One driving field, three time supports
--------------------------------------

Use ``system.cumulants`` to specify the statistics of the additive driving
field. Each entry gives the rank (``order``), bare ``kernel`` and time
``support``. The same :ref:`MSR expansion <driving-support>` propagates a
random initial condition and injects non-Gaussian noise during evolution.

For example, take a constant linear response, an initial value of
:math:`-1` or :math:`2` with probabilities :math:`2/3` and :math:`1/3`,
and independent compensated unit Poisson jumps at rate 0.4. The initial
variance and third cumulant both equal 2. The jumps add 0.4 per unit
time to each. Subtracting the mean jump rate keeps the mean zero.
Only ranks two and three are needed for these observables.

.. literalinclude:: ../../examples/driving_cumulants.yaml
   :language: yaml

Run ``sft-wick run examples/driving_cumulants.yaml`` from the checkout.
The connected three-point function is :math:`2+0.4t`. At times 0, 1 and 2
the table gives 2, 2.4 and 2.8. Both third cumulants enter at expansion
order one. In Python, inspect their separate contributions at time 2.

.. code-block:: python

   import sft_wick as sw

   start = sw.FixedTime(0.0)
   jumps = sw.EqualTime()
   system = sw.System.from_cumulants(
       sw.FieldSpec(), sw.DiagonalA(gamma=[0.0]),
       [
           sw.Cumulant(2, [[2.0]], start),
           sw.Cumulant(3, [[[2.0]]], start),
           sw.Cumulant(2, sw.ConstantImpulse(0.4), jumps),
           sw.Cumulant(3, [[[0.4]]], jumps),
       ],
   )
   expansion = system.expand(
       ("phi(x)", "phi(y)", "phi(z)"), orders=(1,), target="connected",
   )
   result = expansion.evaluate(
       system.propagators(t_max=2.0), positions={"x": 0., "y": 0., "z": 0.},
       t_final=2.0, component_pair=(0, 0, 0), method="gauss_legendre",
   )
   print(result.by_vertex_type)  # I3 contributes 2 and Q3 contributes 0.8

.. list-table:: Kernels by time support
   :header-rows: 1

   * - YAML / Python
     - Rank two
     - Rank three and above
   * - ``continuous`` / ``Continuous()`` (default)
     - A ``kappa2`` block / a ``Kappa2`` spec
     - One time per leg, default name ``K{rank}``
   * - ``equal_time`` / ``EqualTime()``
     - An additive ``sigma2`` block / a ``ConstantImpulse`` or ``CustomImpulse``
     - One shared time, default name ``Q{rank}``
   * - ``fixed_time`` / ``FixedTime(t_min)``
     - Initial covariance matrix
     - All legs at ``t_min``, name ``I{rank}``

For initial terms, give one spatially constant symmetric component tensor
per rank. Rank one is the initial mean vector. YAML binds ``fixed_time``
to ``system.t_min``. Python checks this time explicitly. Interior jumps
and mixed cumulants between initial and later driving are unsupported.
For a mixing covariance, set ``diag_C: false`` in both ``expand`` and
``propagators``.

Each bulk support accepts one second cumulant. An omitted covariance
contributes zero. Higher bulk ranks take inline tensors or, in Python,
callables with the ``NonLocalVertex`` signature. Use ``name`` to distinguish
multiple contributions of the same rank and support. As with all bare
couplings, the workflow applies the MSR factors.

Use the list in place of ``noise``, ``nonlocal_vertices`` and
``initial_state``. The resolved configuration uses those three familiar
blocks. If a kernel fails during construction, the error names its
resolved path, e.g. ``system.noise.sigma2.amplitude`` for the amplitude
of an equal-time covariance. Keep the block form for multiplicative
noise, precontracted vertices or higher-order YAML module hooks.
To combine an existing
``InitialState`` with other terms in Python, unpack
``*state.as_cumulants(t_min)`` into the list.

Initial data
------------

The shorthand ``System(initial_state=InitialState(...))`` or
``system.initial_state`` in YAML groups the fixed-time cumulants above.
The initial state is independent of the later drive. Its covariance
contributes :math:`G(t,t_0)\Sigma_0 G(t',t_0)^{\mathsf{T}}` to the free
two-point function. Here :math:`G(t,t_0)=R(t,t_0)` for :math:`t>t_0`
and :math:`G(t_0,t_0)=I` includes the full initial kick. Supply the driven
covariance when using a custom closed form with an initial state.
A tensor in ``initial_state.cumulants`` gives one boundary vertex named by its rank,
such as ``I3`` for the third cumulant. Each insertion contributes one
perturbative order. A ``TabulatedC`` table supplies the complete covariance
and cannot be combined with a separate initial covariance.

Set ``mean`` to the initial component vector. The free mean
:math:`m_0(t)=G(t,t_0)m_0(t_0)` translates each local polynomial coupling.
Each resulting lower-rank vertex retains the original perturbative
order and vertex-type label. Raw moments include the deterministic mean
at each external physical field. Connected moments of two or more fields
need only the translated fluctuation expansion.

Use an integration method that evaluates time-dependent couplings, such
as ``gauss_legendre``, for a nonzero mean. Pairing certificates apply to
ordinary Wick contractions and are unavailable when reconstruction
adds external deterministic factors. The diagram display uses absorbed
response attachments for these factors.

Kramers–Moyal vertices and finite embeddings
--------------------------------------------

Declare each homogeneous polynomial term of a local Itô generator in
``system.km_vertices`` or with ``KramersMoyalVertex``. The first
``n_psi`` axes of its bare tensor are response indices. The remaining
axes multiply physical fields at the same point. The workflow includes
the factorial and MSR phase in the lowering.

For multiplicative white noise, optional ``g2`` gives the quadratic
amplitude tensor. A numeric ``alpha`` in [0, 1] sets the stochastic
convention used in the drift conversion. When omitted, the existing
interpretation setting supplies 0 for Itô or 0.5 for Stratonovich.

Set ``system.embedding`` or call ``embed_system`` to add a finite temporal
kernel to a system with constant diagonal rates and constant white
driving. Use a zero-amplitude smooth noise kernel in the physical system.
Matérn-3/2 and damped cosine support additive and random-rate forcing.
Prony and Erlang kernels implement memory acting on a physical component.
Choose ``start: stationary`` for a stationary hidden noise law or a joint
stationary memory law. In YAML use ``expand.diag_R: false`` and
``propagators.diag_C: false``. Observable component indices still refer
to the physical field. The temporal driving and initial law are shared
across the positions of the embedded system.

For a shared coloured random rate, set ``mode: random_rate`` and supply
an ``N × N`` matrix ``coupling``. Entry ``[a][b]`` multiplies
:math:`x_b(t)\eta(t)` in the equation for :math:`x_a`. The same scalar
:math:`\eta` drives every entry. A scalar coupling retains the single
``target`` component convention. An exponential kernel with
``sigma_t = tau``, ``lam = 1/(2*tau)`` and a stationary start has unit
integrated covariance on the real line. Its white limit gives the
Stratonovich drift correction :math:`G^2 x/2` for rate matrix :math:`G`.
Run ``sft-wick run examples/demo5/colored_rate.yaml`` for the equal-time
second moments of two components with asymmetric :math:`G`.

YAML configuration reference (L2)
---------------------------------

The YAML schema mirrors the L1 constructor signatures one-for-one:
anything expressible in L1 Python has a YAML equivalent. This section
is the **complete reference** for every key the parser recognises.

Top-level structure
~~~~~~~~~~~~~~~~~~~

Every config has five top-level blocks (``output`` is optional):

.. code-block:: yaml

   system: {...}        # physics spec: field, linear op, noise, vertices
   expand: {...}        # diagram enumeration: observable, orders, flags
   propagators: {...}   # C-cache build: t_max, grid, c_method, hooks
   sweep: {...}         # numerical evaluation: grid, integrator, parallel
   output: [...]        # optional: emit table / npz / plot / resummed outputs

Annotated full example
~~~~~~~~~~~~~~~~~~~~~~

Every key the parser recognises, with its default value and a
one-line note. Drop unused keys; only the marked **required**
fields must be present.  A key the parser does not read raises a
:class:`~sft_wick.workflow.config.ConfigError` (a ``ValueError``) that
gives its dotted path and the nearest keys its block accepts, so a
misspelt key cannot fall back to its default.  ``sft-wick schema``
prints the same keys as a JSON Schema; see `Checking a config`_.

.. code-block:: yaml

   # ============================================================
   # system: physics specification
   # ============================================================
   system:
     field:
       name: phi             # required: field-symbol prefix used in observables
       n_components: 2       # required: number of internal components N

     linear:
       type: diagonal        # 'diagonal' (DiagonalA) | 'explicit' (ExplicitR)
       # ---- type: diagonal (A_{ab} = -γ_a δ_{ab}) ----
       gamma: [1.0, 1.0]     # length-N constant rates, OR
       # gamma_module: ./drift.py        # dotted path to callable γ(t)→array(N)
       # gamma_attr: gamma               # default 'gamma'
       # t_max_cache: 20.0               # γ-spline upper end (default 100.0); propagators.t_max may not exceed it
       # t_min_cache: 0.0                # γ-spline lower end (default 0.0); System extends it down to t_min
       # n_grid_cache: 400               # γ-spline node count (default ceil((t_max_cache - t_min_cache)/dt), else 200)
       # ---- type: explicit (user-supplied R(t1, t2)) ----
       # R_time_module: ./R_time.py      # path to a .py exporting R_time(t1, t2)
       # R_time_attr:   R_time           # default 'R_time'
       # iso_R:         true             # true: a scalar R; false: an (N, N) matrix

     noise:
       kappa2:
         type: separable_translation     # 'separable_translation' | 'separable_rotation'
                                         # | 'callable_module'
         temporal: {type: exponential, lam: 0.05, sigma_t: 0.3}
                                         # 'exponential' | 'gaussian' | 'custom'
         spatial:  {type: exponential, sigma_x: 1.0}
                                         # 'exponential' | 'gaussian' | 'custom'
         # temporal: {type: custom, module: ./kernels.py, attr: temporal}
         #                                 # any callable κ(Δt) -> float; 'attr'
         #                                 # defaults to the block's name
         # angular: {type: legendre, coeffs: [1.0, 0.2]}  # separable_rotation
                                         # 'legendre' | 'custom'
       sigma2: null                      # optional δ-correlated white-noise floor
                                         # 'constant'        -> {type: constant, amplitude: 0.01}
                                         #                      amplitude: a number (× I_N), or a
                                         #                      symmetric N × N nested list
                                         # 'callable_module' -> {type: callable_module,
                                         #                       module: ./sigma2.py, attr: sigma2}
                                         # callable signature: sigma2(n1, lam, n2) -> (N, N)

     vertices:                           # zero or more local F vertices (bare F tensor)
       - name: F                         # unique across vertices and nonlocal_vertices
         coupling: [[[0.0,0.0],[0.0,1.0]], [[0.0,0.5],[0.5,0.0]]]   # shape (N,)*n
         # OR
         # coupling_path: ./F.npy        # path to .npy file (relative to YAML)
         # OR (for spacetime-dependent F)
         # coupling_module: ./F_dynamic.py
         # coupling_attr:   coupling_fn
         # rank: 3                       # required for a callable coupling
         # coupling_vectorized: false

     nonlocal_vertices: []               # zero or more non-local κ^(m) vertices
       # - name: K
       #   order: 3                      # required: m, the number of ψ-legs
       #   coupling_module: ./k3.py      # or coupling / coupling_path, shape (N,)*m
       #   coupling_attr:   coupling_fn  # default 'coupling_fn'
       #   coupling_vectorized: false    # set true if attr is the batched contract
       #   equal_time: false             # one shared time for the m legs
       #   already_R_contracted: false   # the callable returns κ^(m)_R
       #   leg_symmetry: none            # 'none' | 'declared' | 'symmetrize'

     # cumulants: []                    # replaces noise, nonlocal_vertices and initial_state
     initial_state: null                 # optional initial law at t_min
       # mean: [0.2, -0.1]
       # covariance: [[0.4, 0.1], [0.1, 0.3]]
       # cumulants: []                   # symmetric tensors of distinct ranks >= 3
     km_vertices: []                     # local Itô generator terms
       # - {name: D3, n_psi: 3, coupling: [[[0.08]]]}
     grouped_vertices: []                # ordered field slots at shared or delayed points
     embedding: null                     # finite state-space extension
       # kernel: {type: matern32, lam: 0.3, sigma_t: 0.8}
       # target: 0
       # mode: random_rate
       # start: stationary

     t_min: 0.0                          # lower bound for time integration domain

   # ============================================================
   # expand: perturbative diagram enumeration
   # ============================================================
   expand:
     observable: ["phi_a(x)", "phi_b(y)"]   # required: a list of operators
     orders:     [0, 1, 2]                  # required: consecutive from zero for resummed output
     target:            moment   # 'moment' | 'connected' (connected_targets.rst)
     routing:           enumerate  # 'enumerate' | 'multiplicity'
     response_phase:    true     # show (-i)^n_response in symbolic output (MSR)
     collect_topology:  true     # spatial-level Wick contraction (faster, default)
     diag_R:            true     # diagonal-R simplification; raises if R has off-diagonal entries
     diag_C:            true     # diagonal-C simplification; raises if C has off-diagonal entries
     iso_R:             null     # null = inferred from the linear operator; true = also strip indices
     iso_C:             false    # true needs C_ab = δ_ab c (contributes c; raises otherwise)
     cache_path:        null     # optional dir/file for joblib expansion cache
     n_jobs:            1        # parallel diagrams per grid point (leave sweep.n_jobs at 1)

   # ============================================================
   # propagators: C-cache build
   # ============================================================
   propagators:
     t_max:              50.0    # required: upper time bound
     n_grid_t:           60      # time-grid resolution (or set dt instead)
     # dt:               0.5     # alternative single-knob: n_grid_t = ceil((t_max - t_min)/dt)

     # spatial-cache modes (all optional; lazy mode if unset)
     homogeneity:        null    # inferred from the covariance kernels
     r_max:              null    # translation full-grid: |x1-x2| upper bound
     n_grid_r:           null
     n_grid_cos:         null    # rotation full-grid: cos θ resolution
     x_max:              null    # general full-grid: positions hypercube edge
     n_grid_x:           null

     # closed-form C hook (machine precision; bypasses the cache)
     # 'auto': built-in closed form for eligible stationary kernels
     # with diagonal constant drift and optional constant white noise
     c_closed_form:           auto
     c_closed_form_module:    null   # ./c_closed_form.py
     c_closed_form_attr:      C_fn   # callable name in the module
     c_table:                 null   # or {path: covariance.npz, method: linear}
     c_closed_form_only:      null   # automatic selection (true = direct, false = table)
     c_closed_form_vectorized: false # batched c_fn returns (n, N, N)

     # quadrature for the inner ∫ R κ² R when no closed form is given
     c_method:           auto         # 'auto' | 'dblquad' | 'gauss_legendre' | 'panel_recursion'
     c_n_gauss:          20           # GL nodes/dim under 'gauss_legendre'; start under 'auto'
     table_rtol:         1.0e-6       # sampled C-table tolerance; null allows unchecked interpolation

     diag_C:             true         # false: tabulate every C_ab, for a C with
                                      # off-diagonal entries (dense R, mixing
                                      # kappa2, matrix sigma2); sets expand.diag_C

     interp_method:      linear       # 'linear' | 'cubic'
     n_jobs:             1
     cache_path:         null         # dir for joblib cache

   # ============================================================
   # sweep: numerical evaluation grid
   # ============================================================
   sweep:
     positions_grid:                    # required: one list per point of the observable,
       x: [0.0]                         # each swept independently; quote a point name
       y: [0.0, 0.5, 1.0, 2.5]          # YAML would read as a number or a boolean ('1', 'on')
     t_final_grid: [1.0, 5.0, 15.0]    # required
     component_tuples: [[0, 0], [1, 1]]
                                       # required: one component index per observable
                                       # operator, so [[0, 1, 1], ...] for a 3-point
                                       # observable.
     # component_pairs: [[0, 0], [1, 1]]   # the older name of the same axis; give one
                                           # or the other

     # Optional: pin external points at UNEQUAL times, swept as a further
     # Cartesian axis (same shape as positions_grid).  Needed for two-time
     # observables such as R(t, t') and C(t, t'); with every external at one
     # time, Theta kills the R joining them and any observable carrying a
     # response leg is identically 0.  Result rows gain a ``t_<point>`` column.
     external_times_grid:
       x: [4.0]
       y: [1.0, 2.0, 3.0]

     orders:           null            # optional subset of expand.orders: one integer
                                       # or a list
     vertex_types:     null            # optional labels, one string (F) or a list
                                       # ([F, FK]); a label joins the sorted names of
                                       # a diagram's distinct vertices, so two F
                                       # vertices give F.  Under the moment target a
                                       # label no diagram at the selected orders
                                       # carries raises and names the labels
                                       # present (see the table for target:
                                       # connected).
     integrate_over:   null            # null | all | one point name (x) | a list
                                       # ([x, y]); a name the observable does not
                                       # use raises when the file is loaded
     # functionals:                    # per-leg time weights and read-outs; excludes
     #   x:                            # integrate_over, a weighted point in
     #     time_weight:                # external_times_grid (drop x: [4.0] above),
     #       weight_module: ./w.py     # and with read-outs the component_tuples (see
     #                                 # "Weighted legs and read-outs" above).  Or
     #                                 # weight: 1.0
     #       weight_attr: weight       # default 'weight'
     #       support: [0.5, 4.0]       # optional; the weight is 0 outside it
     #       breakpoints: [2.0]        # optional; jumps and kinks of the weight
     #       t_final: any              # a number, any, or omitted (one t_final)
     #     readout: [1.0, 0.0]         # one coefficient per component; then
     #   y:                            # every point needs one
     #     readout: [0.0, 1.0]

     method:           qmc_vectorized  # 'qmc_vectorized' | 'qmc' | 'qmc_scalar'
                                       # | 'gauss_legendre' | 'nquad' | 'exact'
     n_samples:        8192            # Sobol samples (QMC paths only)
     qmc_replicas:     null            # optional independent scrambles
     qmc_heavy_tail:   false           # optional weight-concentration check
     seed:             42              # Sobol seed (QMC paths only)
     n_gauss:          8               # GL nodes per dimension or 'auto'
     gl_tol:           null            # positive relative tolerance with n_gauss: auto
     gl_error:         false           # convergence difference at n_gauss + 4 for fixed order
     gl_chunk_size:    4096            # GL nodes per batch; null = eager grid
     qmc_coupling_chunk_size: null     # opt-in dynamic coupling batches only
     reuse_integrands: false           # opt-in static preparation per component tuple

     # Lookup reuse and contraction order (see "Explicit lookup reuse and
     # contraction order" below, and resources.rst)
     propagator_cache_bytes:    null      # byte budget for repeated propagator lookups;
                                          # null or 0 disables the cache
     propagator_cache_contract: null      # 'fixed_model', required by a positive budget
     contraction_backend:       ordered   # 'ordered' | 'einsum' | 'factorized'
     contraction_max_bytes:     67108864  # workspace budget of einsum / factorized (64 MiB)

     n_jobs:           1               # parallel over grid points
                                       # (leave expand.n_jobs at 1 when parallel)
     executor:         loky            # 'loky' | 'threads'

   # ============================================================
   # output: optional artefact emitters (list of plugins)
   # ============================================================
   output:
     - {type: table, format: markdown, path: results.md}
     - {type: npz,   path: results.npz}
     - {type: plot,  path: result.png, x: y, y: value, hue: order, facet_col: t_final}
     - {type: resummed, epsilon: 0.1, ray: {F: 1}, path: result.json}
     - {type: record, path: run.json, source_files: []}  # optional relative Python source paths

Section reference: ``system``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 18 18 36

   * - Field
     - Type
     - Default
     - Notes
   * - ``field.name``
     - ``str``
     - **required**
     - Field-symbol prefix used in ``expand.observable`` (e.g. ``phi``)
   * - ``field.n_components``
     - ``int``
     - **required**
     - N, the number of internal components per field
   * - ``linear.type``
     - ``str``
     - ``"diagonal"``
     - ``"diagonal"`` -> :class:`~sft_wick.workflow.DiagonalA`; ``"explicit"`` -> :class:`~sft_wick.workflow.ExplicitR`, scalar or matrix-valued (``iso_R``).
   * - ``linear.gamma``
     - ``list[float]`` of length N (or 1)
     - **required** unless ``gamma_module`` set (``type: diagonal``)
     - Constant decay rates :math:`\gamma_a`.  One rate stands for every component; a bare number is read as such a list, so ``--override system.linear.gamma=1.5`` works
   * - ``linear.gamma_module``
     - ``str`` (path)
     - ``null``
     - (``type: diagonal``) dotted-path / relative-path to a ``.py`` file exporting a callable ``γ(t) → ndarray(N,)``
   * - ``linear.gamma_attr``
     - ``str``
     - ``"gamma"``
     - Attribute name in ``gamma_module``
   * - ``linear.t_max_cache``
     - ``float``
     - ``100.0``
     - (``type: diagonal``) upper end of the cumulative-integral spline :math:`\Gamma_a(t) = \int_{t_c}^t \gamma_a`, :math:`t_c` = ``t_min_cache``.  ``System.propagators`` refuses a ``t_max`` above it
   * - ``linear.t_min_cache``
     - ``float``
     - ``0.0``
     - (``type: diagonal``) lower end of the Γ spline; ``System`` extends it down to ``system.t_min``
   * - ``linear.n_grid_cache``
     - ``int``
     - derived from ``dt``, else ``200``
     - (``type: diagonal``) spline node count for cumulative Γ, ``ceil((t_max_cache - t_min_cache) / dt)`` when ``dt`` is set
   * - ``linear.R_time_module``
     - ``str`` (path)
     - **required when** ``type: explicit``
     - Path to a ``.py`` file exporting a callable ``R_time(t1, t2) -> float``, or ``-> (N, N)`` under ``iso_R: false``. It need not vanish for ``t1 < t2``: the integrators apply Θ.
   * - ``linear.R_time_attr``
     - ``str``
     - ``"R_time"``
     - Attribute name in ``R_time_module``
   * - ``linear.iso_R``
     - ``bool``
     - ``true``
     - (``type: explicit``) ``true``: the callable returns a scalar; ``false``: it returns an ``(N, N)`` matrix.  Checked for shape when the config is loaded
   * - ``linear.R_time_vectorized``
     - ``bool``
     - ``false``
     - (``type: explicit``) ``true``: the callable also accepts two arrays of shape ``(n,)`` and returns ``(n,)`` or ``(n, N, N)``; the batched integrators call it once per batch.  Checked against the scalar calls when the config is loaded
   * - ``noise.kappa2.type``
     - ``str``
     - **required**
     - ``"separable_translation"`` (1-D r), ``"separable_rotation"`` (Legendre angular), ``"callable_module"``
   * - ``noise.kappa2.temporal``
     - block
     - **required** (separable variants)
     - ``{type: exponential|gaussian|matern32, lam, sigma_t}`` or ``{type: damped_cosine, lam, sigma_t, omega}``. Use ``{type: custom, module: ./kernels.py, attr: temporal}`` for a callable ``κ(Δt) → float``. See :doc:`expressions`.
   * - ``noise.kappa2.spatial``
     - block
     - **required** (``separable_translation``)
     - ``{type: exponential|gaussian, sigma_x}``, or ``{type: custom, module: ..., attr: spatial}`` for any callable ``κ(r) → float``. For ``separable_rotation``, use ``angular: {type: legendre, coeffs: [...]}`` or ``{type: custom, ...}`` (``κ(cos θ) → float``) instead.  A custom block's ``attr`` defaults to the block's own name.
   * - ``noise.sigma2``
     - block or ``null``
     - ``null``
     - Optional δ-correlated white-noise variance.  Three flavours: ``{type: constant, amplitude: 0.01}``, where the amplitude is a number (read as ``amplitude × I_N``) or a symmetric ``N × N`` nested list (the matrix form mixes the components, so it needs ``propagators.diag_C: false``); ``{type: callable_module, module: ./fn.py, attr: sigma2}`` for a user-supplied ``sigma2(n1, lam, n2) → (N, N)`` (mirrors the ``kappa2.callable_module`` pattern; the spec is wrapped via ``CustomImpulse``); or ``{type: multiplicative, g0: [[...]], g1: [[[...]]], interpretation: ito|stratonovich}`` for white noise whose amplitude depends on φ (:class:`~sft_wick.workflow.specs.MultiplicativeImpulse`; optional ``vertex_names``, ``drift_names``), whose ``D0 = g0 g0ᵀ`` is dense in general and then needs ``propagators.diag_C: false``
   * - ``vertices``
     - list of blocks
     - ``[]``
     - Local F vertices; see :ref:`vertex spec <vertex-spec>` below
   * - ``nonlocal_vertices``
     - list of blocks
     - ``[]``
     - Non-local κ^(m) vertices; same vertex-spec
   * - ``t_min``
     - ``float``
     - ``0.0``
     - Lower bound for time integration

.. _vertex-spec:

**Vertex spec.**  Every ``vertices[]`` / ``nonlocal_vertices[]`` entry needs a ``name``, unique across both lists (the coupling values are keyed by it), and exactly one of the following to define the coupling.  A tensor coupling must have every axis of length N: ``(N,)*order`` for a non-local vertex, ``(N,)*n`` for a local one whose first axis is the ψ leg.

.. list-table::
   :header-rows: 1
   :widths: 28 50 22

   * - Form
     - Meaning
     - When to use
   * - ``coupling: [[...]]``
     - Inline nested-list tensor literal
     - Small, ≤ 4 components
   * - ``coupling_path: ./F.npy``
     - Path to ``.npy`` file (loaded as ``np.ndarray``)
     - Larger or precomputed tensors
   * - ``coupling_module: ./fn.py`` + ``coupling_attr: name``
     - Spacetime-dependent callable (per-sample contract by default)
     - When the coupling depends on leg positions/times (e.g. demo2's :math:`\kappa^{(3)}`)
   * - + ``coupling_vectorized: true``
     - Switches the loaded callable to the batched contract
     - When the callable does heavy work that vectorises well

Non-local vertices additionally **require** ``order: <m>`` (the number
of ψ-legs) and accept two specialisation flags:

.. list-table::
   :header-rows: 1
   :widths: 22 56 22

   * - Flag
     - Meaning
     - When to use
   * - ``equal_time: true``
     - Callable returns the equal-shell cumulant
       :math:`\zeta_{eq}(n_1,\ldots,n_m;\lambda)` (one shared time
       across all m legs)
     - Cosmological equal-shell bispectrum, single-shell limber
   * - ``already_R_contracted: true``
     - Callable returns the R-contracted form
       :math:`\kappa^{(m)}_R(\gamma; z_1', \ldots, z_m')` evaluated at
       the **partner** spacetime points; sft-wick absorbs the m
       R-propagators on this vertex's legs (no per-leg integration)
     - Narrow-kernel :math:`\kappa^{(m)}` where the m leg-time
       integrations are too expensive (e.g. squeezed κ³ at
       :math:`\ell_{max} \to \infty`)

The two flags are **mutually exclusive**: combining them is rejected
at construction time.

Section reference: ``expand``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 16 16 44

   * - Field
     - Type
     - Default
     - Notes
   * - ``observable``
     - ``list[str]``
     - **required**
     - e.g. ``["phi_a(x)", "phi_b(y)"]``; component letters are MSR-fixed-indices, spatial args are the keys later swept by ``sweep.positions_grid``.  Operators that share a component letter carry one index, so a component tuple must give them the same value
   * - ``orders``
     - ``int`` or ``list[int]``
     - **required**
     - e.g. ``[0, 2, 4]``; one integer is one order
   * - ``response_phase``
     - ``bool``
     - ``true``
     - Multiply the symbolic output by :math:`(-i)^{n_R}` (MSR). ``false`` shows it without the phase. Integrated numbers always carry the phase
   * - ``collect_topology``
     - ``bool``
     - ``true``
     - Spatial-level Wick contraction (avoids combinatorial explosion). ``false`` is refused at an order above 0, which it builds no diagrams for; ``compute_moment`` at L0 gives the expression
   * - ``diag_R`` / ``diag_C``
     - ``bool``
     - ``true``
     - Apply diagonal-propagator simplification (collapses index sums where R/C is component-diagonal).  Raises ``ValueError`` when R or C has off-diagonal entries (from a dense R, a component-mixing κ² or a white-noise matrix); for C, set ``propagators.diag_C: false``, which sets this flag with it and tabulates every ``C_ab``.  A callable κ² or σ² is read at a few times and scalar positions here, and again at the positions and over the time window of the sweep
   * - ``iso_R`` / ``iso_C``
     - ``bool`` or ``null``
     - ``null`` / ``false``
     - Strip equal component indices from R/C entirely (treats diagonal entries as a single scalar).  ``iso_R: null`` is inferred from the linear operator.  ``iso_C: true`` requires ``C_ab = δ_ab c``, contributes ``c`` per C propagator, and raises ``ValueError`` otherwise
   * - ``cache_path``
     - ``str`` or ``null``
     - ``null``
     - Directory or ``.joblib`` file for caching the symbolic expansion
   * - ``n_jobs``
     - ``int``
     - ``1``
     - Parallelise over diagrams within each grid point. Leave ``sweep.n_jobs`` at 1 when parallel.
   * - ``target``
     - ``str``
     - ``"moment"``
     - ``"moment"``, ``"connected"``, ``"self_energy"``, or ``"skeleton"``. The latter two select two-point self-energy insertions. See :doc:`connected_targets`.

.. _two-time-observables:

Two-time observables: ``R(t, t')`` and ``C(t, t')``
----------------------------------------------------

The response propagator is retarded, so ``<phi(u) psi(y)> = R(u, y)`` vanishes
when its two legs sit at the same time.  A sweep pins every external at
``t_final`` unless told otherwise, which means an observable carrying a
response leg evaluates to **exactly zero everywhere**.  Two things are needed
to get a non-trivial answer:

1. Name the **response field** in the observable: ``psi_b(y)`` alongside
   ``phi_a(x)``.
2. Separate the external times with ``external_times_grid``.

.. code-block:: yaml

   expand:
     observable: ["phi_a(x)", "psi_b(y)"]
     orders: [0, 2]

   sweep:
     positions_grid: {x: [0.0], y: [0.0]}
     t_final_grid: [4.0]
     external_times_grid: {x: [4.0], y: [1.0, 2.0, 3.0]}
     component_pairs: [[0, 0]]

Each named point contributes a ``t_<point>`` column to the result rows, and
``SweepResult.totals()`` groups by them.  For the free theory the order-0 term
is the bare propagator ``exp(-gamma (t - t'))``:

.. code-block:: text

   |   t_x |   t_y |     value |
   |     4 |     1 | 0.0497871 |
   |     4 |     2 | 0.135335  |
   |     4 |     3 | 0.367879  |

Three requests are rejected rather than silently mis-answered: a time outside
the propagator table (see :ref:`table-limits`), an empty list in the grid
(which would produce no rows), and a point whose ``t_<point>`` column would
collide with an existing one.  A response observable warns when its value is
exactly 0 because no physical external point can be later than one of its
response points: when the earliest time that response point can take is not
earlier than the latest time every physical point can take.  A pinned point
sits at its time, a point that ``integrate_over`` sweeps runs from ``t_min`` to
the latest of ``t_final`` and the pinned times, and any other point sits at
``t_final``.  A sweep warns once for its grid, and ``sft-wick run --dry-run``
warns as the run would.

.. _n-point-sweeps:

n-point observables: ``component_tuples``
-----------------------------------------

An observable of three or four operators is swept like a 2-point one; its
component axis carries one index per operator:

.. code-block:: yaml

   expand:
     observable: ["phi_a(x)", "phi_b(y)", "phi_c(z)"]
     orders: [1]

   sweep:
     positions_grid: {x: [0.0], y: [0.8], z: [-0.5]}
     t_final_grid: [1.7]
     component_tuples: [[0, 1, 1], [1, 1, 1]]

Each result row carries the tuple in the columns ``a``, ``b``, ``c``, ...,
named by position, whatever index letters the observable uses, so a 2-point
sweep keeps its ``a``, ``b``.  ``SweepResult.totals()`` groups by them.
The same argument is available in Python as
``Expansion.sweep(component_tuples=[(0, 1, 1), ...])``;
``component_pairs`` is its older name and still takes 2-point pairs.

Refused rather than mis-answered: a tuple whose length differs from the
number of operators, an index outside ``0 .. N-1``, a tuple or a grid value
listed twice (``totals()`` would add the copies together), and a spatial
label that collides with a component column.

``examples/demo4/config_level_a.yaml`` and ``config_level_a_4pt.yaml`` run
demo 4's free-field 3- and 4-point functions this way, for every component
triple and quadruple.


Section reference: ``propagators``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 18 16 38

   * - Field
     - Type
     - Default
     - Notes
   * - ``t_max``
     - ``float``
     - **required**
     - Upper time bound. Sets the C-cache time grid
   * - ``n_grid_t`` / ``dt``
     - ``int`` / ``float``
     - ``60`` / derived
     - Pick **one**. ``dt`` derives ``n_grid_t = ceil((t_max - t_min)/dt)``. See :doc:`discretization`
   * - ``homogeneity``
     - ``str``
     - auto
     - Override the inferred :ref:`spatial symmetry <homogeneity-modes>` only if it holds for the entire covariance. ``"translation"`` keys C on ``|x1 - x2|``. ``"rotation"`` keys C on ``x1 · x2``. ``"general"`` retains both positions
   * - ``r_max`` + ``n_grid_r``
     - ``float`` + ``int``
     - ``null``
     - Translation full-grid mode; give both or neither.  One alone, or either under another homogeneity, is refused before the run, since it would be ignored.  A separation past ``r_max`` is refused (:ref:`table-limits`)
   * - ``n_grid_cos``
     - ``int``
     - ``null``
     - Rotation full-grid mode; refused under another homogeneity
   * - ``x_max`` + ``n_grid_x``
     - ``float`` + ``int``
     - ``null``
     - General full-grid mode; give both or neither, refused under another homogeneity.  A position past ``x_max`` is refused (:ref:`table-limits`)
   * - ``c_closed_form``
     - ``str``
     - ``"auto"``
     - ``"auto"`` (default) selects a built-in C when available and otherwise uses ``c_method``. ``null`` selects quadrature. A ``c_closed_form_module`` supplies your own form and takes precedence over both. See :ref:`integrator-choice`.
   * - ``c_closed_form_module``
     - ``str``
     - ``null``
     - Path to ``.py`` module exporting a closed-form ``C_fn(n1, t1, n2, t2) → (N, N)``
   * - ``c_closed_form_attr``
     - ``str``
     - ``"C_fn"``
     - Attribute name in the module
   * - ``c_closed_form_only``
     - ``bool | null``
     - ``null``
     - Use a built-in or explicitly vectorised user closed form directly when no complete spatial grid is requested. Set ``true`` for direct lookup or ``false`` for a table
   * - ``c_closed_form_vectorized``
     - ``bool``
     - ``false``
     - ``C_fn`` returns ``(n, N, N)`` on the direct path. Times have shape ``(n,)`` and positions have shape ``(n,)`` or ``(n, d)``
   * - ``c_method``
     - ``str``
     - ``"auto"``
     - Quadrature for the inner :math:`\int R\kappa^2 R`, used only when no closed form applies. ``"auto"`` (default) is Gauss-Legendre with the node count refined from ``c_n_gauss`` until the rule is converged at 23 probe cells of the table, for user callables too; ``"gauss_legendre"`` forces fixed-``c_n_gauss`` GL (18-100× faster on piecewise-analytic κ²) and ``"dblquad"`` forces the adaptive rule, with no convergence check. ``"panel_recursion"`` builds the time table as a whole for native separable kernels and nonnegative diagonal damping. See :ref:`integrator-choice` below
   * - ``c_n_gauss``
     - ``int``
     - ``20``
     - GL nodes per dimension when ``c_method: gauss_legendre`` (cost ``c_n_gauss²`` per sub-region); under ``auto`` the count the refinement starts from, tested at least once however large, and the table uses the converged count that ``c_source`` and ``--dry-run`` report
   * - ``table_rtol``
     - positive ``float`` or ``null``
     - ``1e-6``
     - Sampled C-table acceptance tolerance in units of component covariance. Full tables are checked on build and lazy tables are checked per spatial key. Direct closed forms use no table. Set ``null`` for deliberate unchecked interpolation
   * - ``diag_C``
     - ``bool``
     - ``true``
     - ``false`` keeps the off-diagonal entries of C: every table holds all :math:`N^2` entries :math:`C_{ab}` and every lookup returns them. Needed when C is not component-diagonal (a dense R, a component-mixing :math:`\kappa^2`, a matrix :math:`\sigma^2`), for which ``true`` is refused: at once for a constant or multiplicative :math:`\sigma^2` with off-diagonal entries, for a dense R that shows the mixing at a few times, and for a callable :math:`\kappa^2` or :math:`\sigma^2` that shows it at a few times and scalar positions; a callable :math:`\kappa^2` or :math:`\sigma^2` that shows none there is refused when the positions and the time window of the sweep show it. A dense R is not read again at the sweep. No closed form is required: a Gauss-Legendre cell costs what a diagonal one costs, a ``dblquad`` cell :math:`N^2` adaptive integrals instead of :math:`N`. Sets ``expand.diag_C`` to ``false`` with it
   * - ``interp_method``
     - ``str``
     - ``"linear"``
     - Spline kind: ``"linear"`` (monotone, default) or ``"cubic"`` (O(h⁴) on smooth grids; ignored under ``c_closed_form_only``)
   * - ``n_jobs``
     - ``int``
     - ``1``
     - Parallel workers for the cache build (``-1`` = all cores via joblib)
   * - ``cache_path``
     - ``str``
     - ``null``
     - Directory or file for caching the built propagator. A schema change invalidates older workflow caches automatically; upgrading to 0.6.1 recomputes cached propagators and expansions on first use. See :doc:`discretization`

.. _table-limits:

What a C table covers
~~~~~~~~~~~~~~~~~~~~~

A C table covers times from ``system.t_min`` to ``propagators.t_max``.  A
full spatial grid also limits positions:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Table
     - Position limit
   * - Translation with ``r_max`` and ``n_grid_r``
     - The distance between any two points is at most ``r_max``
   * - General with ``x_max`` and ``n_grid_x``
     - Every point is in ``[-x_max, x_max]``
   * - Rotation
     - None; :math:`\cos\theta` is in ``[-1, 1]`` by construction
   * - Lazy translation or general
     - None; a table is built for each position asked for

Workflow tables are checked before they can serve a correlator. The check
samples off-grid times in both time orders, physical grid knots and, for a
full spatial table, offsets along the spatial axes and inside sampled
space-time cells. It compares
the candidate with closed-form C when available, or with a refined rule
using different quadrature nodes. Each component is scaled by the
geometric mean of its two collocated variances, sampled at five equal-time
anchors across the interval. The reported estimate is 1.25 times the
largest sampled residual in these units.

An error names the worst sampled times, positions and component. Time
grid refinement, spatial grid refinement and node quadrature refinement
address the corresponding categories. A lazy recipe has no measurements
before its first lookup. Successful measurements are available from
``props.cache.table_certificates`` and failed measurements from
``CTableAccuracyError.certificate``. The low-level
``PropagatorCache(table_rtol=...)`` enables the same check on demand.

Past these limits a lazy table would clamp to its edge and a full-grid table
would extrapolate, so a request outside them is refused.  ``sft-wick validate``
and ``sft-wick run`` stop before the expansion, with exit status 2 and one
line that names the entry:

.. code-block:: text

   sft-wick: config error [invalid_value] sweep.t_final_grid[1]: time 5.0 is past propagators.t_max=2.0, where the C table ends; the table would return a clamped or extrapolated value

:meth:`~sft_wick.workflow.Expansion.evaluate` and
:meth:`~sft_wick.workflow.Expansion.sweep` raise ``ValueError``, a sweep before
its first point.  ``PropagatorCache.C_at_batch`` refuses such a lookup too, so
a caller at L0 is covered.

A value within rounding of a limit is read at the limit, so ``t_final`` equal
to ``t_max`` is valid.  ``t_final`` is compared only when a point of the
observable is left free, and a point in ``integrate_over`` counts as free:
with every point pinned by ``external_times_grid`` it is not read, and it can
be anything.  With direct closed-form lookup no table is built and none of
these limits applies; a time before ``t_min`` is then neither refused nor
given a meaning, and a response operator pinned there reads R of that time.

On the direct path, ``PropagatorCache.C_value`` can return a read-only cached
matrix. Call ``.copy()`` on that matrix before modifying it in place.

A callable ``gamma`` puts a second limit on time, which holds with or without
a table: R reads a spline that covers ``t_min_cache`` to ``t_max_cache``, and
would extrapolate past it.  With a table ``t_max`` already keeps every time
inside, since ``propagators.t_max`` above ``t_max_cache`` is refused.  Under
``c_closed_form_only`` nothing else does, so a time past the spline stops
``sft-wick validate`` and ``sft-wick run`` the same way, and raises
``ValueError`` from :meth:`~sft_wick.workflow.Expansion.evaluate`,
:meth:`~sft_wick.workflow.Expansion.sweep` and the R callable itself.  A
constant ``gamma`` or an ``ExplicitR`` has no spline.

The R callable refuses only a read: an acausal pair is 0 wherever it sits.  The
checks before a run go by the request, by one rule at every level, since
``validate`` has no diagrams: the request reads R if a leg is a response field,
or if it selects an order above 0 in a system with a vertex.  They then count
every time it names.  So a pinned ``psi`` later than its ``phi``, a point in
``integrate_over`` that a pinned point caps, and an order that holds no diagram
are refused at a time no R reaches.  Lower ``t_final`` or raise
``t_max_cache``.  Order 0 of ``phi`` legs holds no R and is not checked, so a
closed form is read at any time there.

Section reference: ``sweep``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 22 14 40

   * - Field
     - Type
     - Default
     - Notes
   * - ``positions_grid``
     - ``dict[str, list[float] | list[ndarray]]``
     - **required**
     - One key per spatial argument in ``expand.observable``, each with a list; a point the observable does not name, and a point it names but the grid omits, are refused when the file is loaded.  Quote a name YAML would read as a number or a boolean (``'1'``, ``'on'``).  Cartesian product
   * - ``t_final_grid``
     - ``list[float]``
     - **required**
     - External upper-time values to evaluate at.  Also the default time for
       any external point not named in ``external_times_grid``
   * - ``external_times_grid``
     - ``dict[str, list[float]]``
     - optional
     - Pin external points at unequal times, swept as a further Cartesian
       axis.  Required for two-time observables; see
       :ref:`two-time-observables`
   * - ``component_tuples``
     - ``list[list[int]]``
     - **required**
     - One component index per observable operator: ``[[0, 0], [1, 1]]`` for a 2-point observable, ``[[0, 1, 1]]`` for a 3-point one.  Each tuple is a further Cartesian axis and fills the result's component columns ``a``, ``b``, ``c``, ...  ``component_pairs`` is the older name of the same axis; give one or the other.  Leave both out when ``functionals`` has read-outs.  See :ref:`n-point-sweeps`
   * - ``orders``
     - ``int``, ``list[int]`` or ``null``
     - ``null``
     - Optional subset of ``expand.orders``; one integer is one order, so ``--override sweep.orders=2`` works.  An order the expansion does not hold raises before the propagators are built.  An order at which the expansion holds no diagram (order 1 with only a cubic vertex) gives one row per grid point with value 0
   * - ``vertex_types``
     - ``str``, ``list[str]`` or ``null``
     - ``null``
     - Filter diagrams by vertex composition (e.g. ``["FK"]`` for demo2's cross-term).  One string is one label, so ``vertex_types: FK`` and ``--override sweep.vertex_types=FK`` select the FK channel.  A label joins the sorted names of a diagram's distinct vertices (two F vertices give ``F``; order 0 gives ``""``).  A label no diagram at the selected orders carries raises before the propagators are built, and the message lists the labels present.  Under ``target: connected`` a label such a diagram could carry (the sorted names of at most that many vertices) is accepted and gives the zero coefficient the connected target reports.  ``System`` refuses vertex names that give two sets one label (``F``, ``K`` and ``FK``) and two vertices with one name
   * - ``integrate_over``
     - ``null`` / ``"all"`` / ``str`` / ``list[str]``
     - ``null``
     - External-time integration: ``null`` = fixed at ``t_final``, ``"all"`` = integrate every external, list = explicit subset.  One string other than ``all`` is one point name, so ``integrate_over: x`` and ``--override sweep.integrate_over=x`` integrate the time of ``x``.  This reading is YAML's: at L1, write ``integrate_over=["x"]``, since ``Expansion.evaluate`` refuses a string other than ``"all"``.  A name ``expand.observable`` does not use is refused when the file is loaded
   * - ``functionals``
     - ``dict[str, dict]`` or ``null``
     - ``null``
     - One entry per external point, with ``time_weight`` (``weight`` or ``weight_module`` and ``weight_attr``, ``support``, ``breakpoints``, ``t_final``), ``readout`` (one coefficient per component), or both.  Excludes ``integrate_over``; with read-outs on every point, ``component_tuples`` and ``component_pairs`` are left out and the result has no component columns.  See :ref:`external-functionals`
   * - ``method``
     - ``str``
     - ``"qmc_vectorized"``
     - ``"qmc_vectorized"`` / ``"qmc"`` / ``"qmc_scalar"`` / ``"gauss_legendre"`` / ``"nquad"`` / ``"exact"``. See :ref:`integrator-choice` below
   * - ``n_samples``
     - ``int``
     - ``8192``
     - Sobol sample count (QMC paths only)
   * - ``seed``
     - ``int`` or ``null``
     - ``42``
     - Sobol seed (QMC paths only); ``null`` draws an unseeded sequence
   * - ``n_gauss``
     - ``int`` or ``"auto"``
     - ``8``
     - GL nodes per dimension (``method: gauss_legendre`` only). Cost scales as ``n_gauss^d`` per consistent order of the kinked time pairs (2 for one pair, up to ``k!`` for ``k`` mutually unordered times; see :ref:`integrator-choice`)
   * - ``n_jobs``
     - ``int``
     - ``1``
     - Parallelise across grid points (``-1`` = all cores). Leave ``expand.n_jobs`` at 1 when parallel.
   * - ``executor``
     - ``"loky"`` or ``"threads"``
     - ``"loky"``
     - Use processes or threads for grid points. Threads require a free-threaded Python with the GIL disabled, native non-lazy translational propagators, and static couplings. Use a closed-form C or a full C table, and leave ``propagator_cache_bytes`` disabled. Use an isolated environment if an optional extension enables the GIL on import
   * - ``gl_chunk_size``
     - positive ``int`` or ``null``
     - ``4096``
     - Maximum GL nodes per batch. A grid of at most this many nodes is the eager grid; a larger one is generated and evaluated in blocks, including every causal/kink piece. ``null`` keeps the eager grid at any size. Used only with ``method: gauss_legendre``; see :ref:`gl-batch-memory`
   * - ``gl_tol``
     - positive float or ``null``
     - ``null`` (uses ``1e-4`` in auto mode)
     - Relative integration tolerance for each diagram with ``n_gauss: auto``.
   * - ``gl_error``
     - ``bool`` or ``"enhanced"``
     - ``false``
     - Include the convergence difference with four extra nodes. The enhanced mode also uses an interlaced rule and an arithmetic budget. Requires ``method: gauss_legendre``.
   * - ``reuse_integrands``
     - ``bool``
     - ``false``
     - Prepare static coupling tensors and spatial analysis once per component tuple within this sweep. Dynamic diagrams keep the ordinary preparation path. The thread executor always prepares once and can reuse the temporal part of a native purely colored OU covariance within the sweep. See below for the memory trade-off
   * - ``qmc_coupling_chunk_size``
     - positive ``int`` or ``null``
     - ``null``
     - Maximum rows per dynamic coupling construction on vectorized QMC paths. Requires sample-separable raw callbacks with stable dtype and trailing shape. R/C and final statistics remain whole; see below
   * - ``qmc_replicas``
     - ``int >= 2`` or ``null``
     - ``null``
     - Independent Sobol scrambles sharing the total ``n_samples`` budget. The number of points per replica must be a power of two
   * - ``qmc_heavy_tail``
     - ``bool``
     - ``false``
     - Diagnose sample-weight concentration and withhold the standard error for flagged results. Requires ``qmc_replicas``

Reusing static integrands in a sweep
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For configuration feedback and an explicit comparison of time/memory choices,
see :doc:`resources`.

Set ``sweep.reuse_integrands: true`` in YAML, or pass
``reuse_integrands=True`` to ``Expansion.sweep``, when many positions or
times share the same static coupling tensors. Each requested component tuple
gets its own prepared integrands, retaining the exact diagram weights, ordered
tensor slots, equal-time aliases and absorbed response lines. Propagators,
coordinates, integration nodes and numerical error estimates are still evaluated
at each grid point. The option works with either sweep or diagram parallelism;
the existing restriction against nested pools remains.

The bindings last for one sweep call. Later calls rebuild them from the current
couplings, so edits to input arrays between sweeps are observed. Coupling callables
are evaluated through the ordinary path at the current sample points, and their
results are never cached. Keep model tensors fixed during a sweep.

Preparation now retains coefficient arrays for all requested component tuples
instead of one point at a time. Memory therefore grows with the component-axis
size and each diagram's surviving tensor dimensions; process workers may carry
additional copies. A short sweep or expensive integration may see little benefit.
The default remains ``false``. Compare full timings including preparation at the
same integrator settings before enabling it for a large model.

Indexed static and dynamic batch-contraction paths no longer prune coefficients
solely because their magnitude is below ``1e-20``. Only exact-zero entries are
skipped by the sparsity check; a reciprocal rescaling of a small coefficient and
a large kernel therefore retains its contribution. This correction applies with
or without ``reuse_integrands``. Existing MSR phase projection tolerances remain.

Reusing coupling expression structure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Large native coupling sums with repeated component assignments prepare a private
ordered execution plan on the first evaluation of each diagram term. It retains
symbol names, index rules and operation order; each evaluation reads the current
coupling tensors and component pins. Scalar and batched arithmetic retain their
existing conversion and summation rules. No callback results or propagator values
are retained by this plan, and no user option is required.

Leaf-only and small expressions, one-assignment contractions, custom expression
nodes and long integer labels keep the ordinary evaluator. Each immutable term
owns its expression wrapper, which rebuilds on pickle. A bounded process-local
cache shares executable cores for matching ordered native metadata after
parameterising component labels. Each wrapper keeps the caller's label mapping;
literal spellings, symbol names, spatial metadata and operation order stay
explicit. This shares execution metadata while every diagram and integration
remains separate. The cache retains no caller tensors or pins.

Within large plans, repeated ordered symbol-index tuples are resolved once per
component assignment when dictionaries, integer pins and numeric arrays have no
custom lookup or indexing hooks. Large batched plans can also reuse indexed
native views or scalars within that assignment, reading each at its first
original occurrence. Every multiplication and addition still occurs in its
original order. No-index reshape results are excluded because they may own
large copies. Changed tensors and pins are read on every new invocation;
custom bindings or arithmetic handlers retain the existing path and errors.

Large scalar plans can also reuse successfully converted indexed reads within
one component assignment for ordinary native NumPy numeric dtypes. Every scalar
shape check and conversion still occurs at the first original occurrence, and
all arithmetic keeps its original order. No-index Symbols stay live. A new
assignment or call reads current inputs again. Extended/custom dtypes, dtype
metadata, custom conversion or arithmetic hooks, and active trace/profile hooks
keep the preceding scalar read policy. The assignment memo retains only
converted Python scalars; numeric arrays remain live inputs on each new call.

Dynamic batches can avoid the sample-zero scalar contraction when conservative
native checks prove its scalar shape, indexing and finite arithmetic will succeed.
The proof limits full-tensor scanning and scalar output size to 4096 elements
respectively; a large tensor with a small pinned slice therefore keeps the old
probe. Custom floating-point/warning handlers, nonfinite values, uncertain shapes,
unsupported nodes and changed NumPy helper protocols also retain scalar-first
evaluation. Unrecognised helper implementations conservatively decline these
optimisations. Batch fallback uses
the exact scalar result and reuses the already materialised tensor stacks.

These mechanisms complement static sweep reuse and bounded GL batches. Their
preparation, numeric checks and metadata have a cost: whole integration timings
and cold/warm measurements still determine their benefit for a workload.

.. _gl-batch-memory:

Bounding Gauss-Legendre batch memory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A Gauss-Legendre integral over ``d`` time variables visits ``n_gauss^d``
nodes, and the eager grid holds coordinates, mapped times and propagator
arrays for all of them at once, so its memory grows with the same power.
``sweep.gl_chunk_size`` (default ``4096``) caps the nodes held at once.  A
grid of at most ``gl_chunk_size`` nodes is the eager grid, with the same
value to the last bit; a larger grid is evaluated in blocks of that many
nodes.  ``null`` / ``None`` keeps the eager grid at any size.  The option is
accepted by ``Expansion.evaluate`` and ``Expansion.sweep``, and by the L0
``integrate_moment``, ``integrate_diagrams`` and
``DiagramIntegrand.integrate_moment_gauss_legendre``.  It must be a positive
integer.  Other integration methods validate the option but do not use it.
The CLI summary displays the GL bound, and the ``--dry-run`` timing probes
use it for warm-up and measured evaluations.

The default rarely needs changing.  Lower it for wide dynamic couplings:
each row of a block holds one raw coupling tensor per dynamic coupling
symbol, ``N^m`` complex entries for a callable ``κ^(m)``, so with ``N^m``
in the thousands a block of 4096 rows is itself large.  Lower it only as far
as the memory requires, because each block carries a fixed Python cost: on
an order-4 grid of 4096 nodes per diagram, a bound of 1024 took 10 % longer
than eager GL and 256 took 40 % longer, and on an order-4 sweep 512 took
twice as long and 64 ten times as long.  Bounds of 4096, 16384 and 65536
took the same wall time as eager GL to within 5 % in every measurement,
with one thread per process:

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Workload (``integrate_over: all``)
     - Bound
     - Wall time
     - Peak RSS
   * - order 2, ``N = 2``, ``n_gauss = 24`` (331 776 nodes)
     - eager / 65536 / 4096
     - 18.2 / 18.0 / 18.4 s
     - 812 / 452 / 127 MB
   * - order 4, ``N = 2``, ``n_gauss = 7`` (117 649 nodes)
     - eager / 65536 / 4096
     - 263 / 265 / 263 s
     - 1272 / 775 / 212 MB

Both rows returned the same total for every bound.  The script is
``tools/benchmark_gl_chunk_size.py``.

The bound removes the out-of-memory failure that used to stop a grid sized
far beyond the machine, so such a grid now runs until it finishes.
``sft-wick run --dry-run`` times one diagram evaluation per order at one
grid point and prints the projected cost before the sweep runs.

Before expanding, the dry run prints the exact counts for ``expand.orders``
and its expansion target. ``pairings`` sums the valid Wick pairings over
vertex sequences. ``weighted pairings`` includes each sequence's multinomial
coefficient. ``typed classes`` counts distinct spatial topology classes per
sequence and sums them at each order. Class counts are shown as ``n/a`` at
order zero, which the expansion contracts directly. The separate cost
estimate counts grouped terms after the sweep's order and vertex-type filters.
The preflight holds the spatial topologies of one vertex sequence at a
time and does not enumerate their component routings. It runs even when
an expansion cache is available. At high orders the extra topology
enumeration can still take time and memory.

The tensor grid is generated directly in blocks, so node coordinates, mapped
times, propagator arrays and dynamic coupling batches have at most
``gl_chunk_size`` rows. This bounds their temporary workspace; it does not
bound the model, propagator caches or static component tensors. Every one of
the ``n_gauss^d`` nodes and every kink partition is still evaluated. Small
blocks repeat dispatch work and can increase wall time. Parallel workers each
hold their own block arrays, so worker count still affects total memory.

The same causal mapping, Jacobians, equal-time and absorbed aliases, external
time limits and component contractions apply within each block. Changing
reduction order can change the rounded result; block totals use
``math.fsum``, while each block retains the existing NumPy reduction. Compare
cancelling observables with a suitable absolute tolerance. The default GL
error of ``0.0`` is a deterministic placeholder.

Batch evaluation is dispatched separately for each block. User-provided
vectorised R, C and coupling hooks must define each sample independently of
batch length or invocation count.
Dynamic coupling phase checks preserve the scale of the entire final kink
partition, separately per component assignment, without retaining sample arrays
or reevaluating samples solely for phase validation. Fixed vector positions are
explicitly broadcast so a
three-node block cannot reinterpret a fixed three-dimensional position as three
scalar positions.

One-dimensional GL rules are model-independent and read-only. A process-local
LRU retains at most 32 rules keyed by node count; it stores no tensor-product
grid, geometry or model data. This is a bound on rule count, rather than bytes.
Rules can be reused across sweep calls; static integrand bindings retain their
one-sweep lifetime described above.

Declared kinks against a fixed external time are also split when the other
endpoint is an integrated external point, including an absorbed vertex's
partner time. Multiple integrated external predecessors in a causal ``max``
lower bound are also ordered, and lower cuts are propagated to resolve the resulting
branch changes. This corrects omitted splits in the previous GL and nquad
paths independently of ``gl_chunk_size``. It can change their values at fixed
resolution for these cases; the quadrature rule on each resulting piece is
unchanged.

Checking convergence with Gauss-Legendre refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``sweep.n_gauss: auto`` with ``method: gauss_legendre`` for per-diagram
control. The optional ``gl_tol`` is a positive relative tolerance (default
:math:`10^{-4}`). The rule concentrates nodes near both ends of each causal
interval and includes the Jacobian in the weights. Three successive rules
use the same integration domain and kink partitions. To return the middle
value, the differences must contract and twice the last absolute change plus
roundoff must meet the tolerance.

The independent check covers the whole integral. With one or two independent
times it uses a composite rule with 512 nodes per time axis. In three or
more dimensions the evaluator can instead compare against analytic integration
for eligible native models with static couplings, diagonal response and
exponential noise, when the expansion fits its work limit. Other diagrams
use two-point GL in 96 equal panels per axis. In three dimensions the
observed decrease must exceed roundoff and account for the discrepancy
between rules. At four or more independent
times that numerical check alone exceeds the supported budget, so auto
declines a nonzero result if it cannot obtain an analytic comparison.
Both discrepancies and arithmetic roundoff enter the estimated absolute error.

Each causal piece must have sufficient floating-point resolution on its
physical clocks. A narrow piece at a large absolute time may have no
representable interior time. Shift the model and observation times to a
local origin in that case. The numerical error estimate is empirical. A
sufficiently localized feature can fall between the nodes of both rules.
Accuracy of the supplied propagators is a separate input.

Each diagram reports ``error_kind="gl_auto"``, its absolute ``error``,
``n_gauss_used`` for the returned value, and ``n_gauss_checked`` for its
finer whole-diagram refinement order. The interior resolution check uses
additional nodes. Sums and aggregated error plots add the absolute diagram
errors in each group. A diagram with no
integration variables reports zero for both node counts. A diagram that
would exceed 24 million evaluation points across refinements, checks and
kink pieces, or exhausts the rule sequence through order 108, raises a
convergence error.
The adaptive rule reserves each batch before evaluation and limits it to
at most 4096 points. When all sampled
values vanish, it requires evidence of an empty domain or a zero coupling.

Set ``sweep.gl_error: true`` in YAML or pass ``gl_error=True`` to
``Expansion.evaluate`` or ``Expansion.sweep`` with
``method="gauss_legendre"``. The same domains and kink partitions are
integrated at the requested node count and again at four more nodes
per dimension. The returned value uses the requested count. Error
columns hold the absolute difference with ``error_kind="gl_delta"``.
For a sum, both rules first form the signed sum of all contributions.
The difference measures numerical convergence between those two rules.
A fine rule with a remaining same-side error can make this difference
smaller than the true quadrature error.

Set ``sweep.gl_error: enhanced`` or pass ``gl_error="enhanced"`` to
also integrate with ``n_gauss + 2`` nodes. The ``error`` field adds
the magnitude of the signed middle–fine difference and an arithmetic
budget to the coarse–fine difference. The budget uses absolute
weighted sums and the operation counts of the weight products and
reductions. The finer rule contributes twice to account for its
evaluation both in the residual diagnostic and at the final scale.
The result has ``error_kind="gl_estimate"`` and ``gl_delta`` retains the
coarse–fine difference. The quadrature estimate is empirical. Its
coverage depends on convergence of the three rules and the accuracy of
the supplied propagators and integrand values. The arithmetic budget
covers the package's observed weighted reduction, with a separate
allowance for final weight products that underflow.

Estimating QMC error with independent scrambles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``sweep.qmc_replicas: 16`` in YAML or pass ``qmc_replicas=16`` to
``Expansion.evaluate`` or ``Expansion.sweep``. For example, a total
budget of 8192 uses 512 points per scramble. Each replica uses a
distinct child seed. Diagrams at a point share those child seeds, so
errors for a group of diagrams are calculated from the signed sum within
each replica. ``Result.error``, ``error_by_order`` and
``error_by_vertex_type`` give the corresponding standard errors.
Sweep totals and supported output tables include ``error`` and
``error_kind`` in this mode. The standard error measures variation
observed across the scrambles. Choose a fixed seed for a reproducible
CLI run. For a Python evaluation or sweep started with ``seed=None``,
the returned result records the generated seed.

Set ``sweep.qmc_heavy_tail: true`` or pass ``qmc_heavy_tail=True`` to
apply a concentration check to the Jacobian-weighted contributions.
A diagram is flagged if a single sample carries at least half of the
total absolute weight, or if the absolute-weight effective sample size
is at most four. This rule also applies when the total budget itself
is that small. The check retains the point estimate. It reports
``error_kind="heavy_tail"`` and an unavailable error for affected
diagrams and any sum that includes them. The error is NaN in Python
numeric results and NPZ, blank in CSV, and null in ``Result.to_dict()``.
On a single-point result, ``qmc_diagnostics`` records the weight share,
effective sample size and adjusted skewness of the replica means by
diagram. The skewness is a descriptive statistic. Zero-dimensional
diagrams and samples with zero total absolute weight provide no weight
diagnostic.

Bounding dynamic coupling stacks in QMC
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``sweep.qmc_coupling_chunk_size: 512`` alongside
``sweep.method: qmc_vectorized`` in YAML, or pass
``qmc_coupling_chunk_size=512`` to ``Expansion.evaluate`` or
``Expansion.sweep``. The L0 ``integrate_moment``, ``integrate_diagrams`` and
``DiagramIntegrand.integrate_moment_qmc_vectorized`` accept the same option.
A positive Python or NumPy integer is required; booleans are rejected.
``null`` / ``None`` keeps the original single coupling call. Static
couplings, integrals with no time variables and a bound at least
``n_samples`` also keep their original path. ``method: qmc`` uses the option
only when its cache selects vectorized QMC. Scalar QMC, GL and nquad validate
the option but do not use it.

This option partitions only construction of dynamic symbol tensors and their
coupling contractions. It assembles one complete contracted coupling array,
then uses the original whole-batch R/C support selection, component phase
checks, Jacobians, causal masking, mean and eight-batch error estimate.
The same single Sobol draw, row order, external times, equal-time aliases and
fixed spatial coordinates are retained. It does not partition propagator
lookups or substitute an average of block means.

Each **raw symbol callback** must compute every sample independently of batch
length, other samples and invocation count, with stable dtype and trailing
shape. Model values, component pins and callback state must remain fixed for
the evaluation. ``vectorized=True`` only declares batch support; it does
not establish these additional properties. Batch normalization, callbacks
that branch on batch length and stateful invocation-dependent kernels are
outside this opt-in contract. Contracted block outputs are checked for numeric
dtype, exact row count and stable dtype/trailing shape before copying. These
checks cannot prove raw callback stability: the built-in promise's complex
output can conceal a raw dtype change.

Vectorized callbacks are called once per symbol per block, in chunk-major
order rather than the original symbol-major order. Nonvectorized callbacks
still evaluate each sample for each active symbol, but their grouping and
exception order can change; symbolic sample-zero shape probes can repeat per
block. Input time views remain independently addressable and are not recycled
through an overwritten scratch buffer. Callbacks retaining inputs or outputs
can prevent memory reclamation.

The bound limits rows in raw dynamic symbol stacks. Full Sobol coordinates,
mapped times, R/C arrays, the contracted coupling output and final values
remain allocated, so this is **not a bound on total memory or RSS**. Native
``OUWhiteCumulant.max_output_bytes`` is checked against each actual requested
batch; a smaller request can fit when the original whole-batch request was
rejected. Its component overflow guards still apply to every request. Native
OU ordinary/scaled arithmetic admission can depend on the requested batch,
so arbitrary partitions can change floating-point rounding. No universal
bitwise equality is promised.

Smaller blocks repeat dispatch, allocations and contractions and can increase
wall time. Benchmark an appropriate block size for the actual workload;
there is no automatic activation. Each parallel worker owns its arrays, and
worker count still affects total memory. The CLI displays a configured QMC
bound and forwards it to dry-run evaluations. Those timing probes use fewer
samples than a large production run and do not certify its memory peak.

Section reference: ``output`` (optional list of plugins)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each list entry is a mapping with a ``type`` and type-specific fields.

.. code-block:: yaml

   output:
     - {type: table,  path: results.md,  format: markdown}     # or csv
     - {type: npz,    path: results.npz}                       # raw arrays
     - {type: plot,   path: result.png,
        x: y, hue: order, facet_col: t_final}                  # matplotlib facet grid
     - {type: resummed, epsilon: 1.0, ray: {F: 1}, path: result.json}

``npz`` and ``plot`` entries require ``path``, and ``plot`` requires
``x``. A ``resummed`` entry requires ``epsilon``, the expansion
parameter at which to evaluate the series. All three requirements are
checked when the file is loaded.

Series diagnostics and resummation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The resummed output writes one Borel–Padé estimate per sweep point. It
includes the band, the contributing approximants, their pole diagnostics,
and the reason for a refusal when the data do not support a value. The
ordinary table and the return value of ``run_workflow`` still contain
perturbative coefficients.

Supply consecutive perturbative orders starting at zero. For
Gauss–Legendre, enable ``sweep.gl_error`` or set
``sweep.n_gauss: auto`` to get coefficient error estimates from
quadrature refinement. By default the perturbative order is the power
of ``epsilon``. A sweep with multiple named vertices requires a ray.
For example, ``{F: 1, K: 2}`` multiplies the configured bare
tensors by ``epsilon`` and ``epsilon**2`` respectively. Each occurrence
counts. Terms beyond the largest power fully determined by the sweep
are omitted.

In Python the same post-processing is available explicitly:

.. code-block:: python

   from sft_wick.resum import SeriesData, borel_pade, domb_sykes, optimal_truncation

   data = SeriesData.from_sweep(sweep, key={"t_final": 2.0}, ray={"F": 1})
   result = borel_pade(data, 1.0)
   growth = domb_sykes(data)
   truncated = optimal_truncation(data, 1.0)

``SeriesData(coeffs, errors)`` also accepts direct coefficient arrays.
Coefficients start at order zero and use the same convention as a
polynomial in ``epsilon``. The band encloses the accepted approximants
with their quadrature and pole ambiguities and includes a parametric
bootstrap of supplied numerical errors. Pole diagnostics include narrow
peaks from complex conjugate pairs close to the integration contour.
The bootstrap assumes
independent errors between coefficients. The band measures agreement
under these diagnostics and need not cover unknown truncation bias.

.. _integrator-choice:

Choosing an integrator (``sweep.method`` and ``propagators.c_method``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two layers in the pipeline run numerical quadrature:

1. **C-propagator construction** (``propagators.c_method``): the
   inner :math:`\int_0^{t_1}\!\int_0^{t_2} R(t_1,\lambda_1)\,
   \kappa^2(\lambda_1,\lambda_2)\,R(t_2,\lambda_2)\,d\lambda` for
   each :math:`(t_1, t_2, n_1, n_2)` cache cell. An available closed
   form evaluates C directly under ``c_closed_form: auto`` or via a
   user-supplied ``c_closed_form_module``.

   Set ``c_closed_form: ou_cse`` for constant diagonal drift and
   separable exponential-temporal noise. In Python, pass
   ``c_closed_form="ou_cse"`` to ``System.propagators``. The formula
   reuses exponentials at each fixed component rate and uses a
   short-time series near ``t_min``.
2. **Diagram evaluation** (``sweep.method``): the outer
   :math:`d`-dimensional time integral over the causal simplex,
   one evaluation per ``(positions, t_final, component_pair)``
   grid point.

For a selected local diagram with static couplings, the Python extension
``sft_wick.ext.treewidth.integrate_treewidth`` accepts a prepared
``DiagramIntegrand`` and a cache with tabulated or closed-form covariance.
Use ``System.iter_diagrams`` to read one order without constructing a
full expansion. The extension eliminates time variables by graph width,
splits each conditional integral at the retained times, and interpolates
the resulting messages separately for each ordering within a panel.
Refine the number of nodes or panels to check interpolation error. The
``contraction_max_bytes`` option limits an individual message or working
block. ``return_stats=True`` also reports the count of input propagator
sample rows. The default sweep integration method is unchanged.

For the integrator the choice is a trade-off: ``nquad`` adapts,
``gauss_legendre`` is faster on a smooth integrand.  For C ``auto`` checks
the rule it takes, which ``dblquad`` does not.

Choose ``propagators.c_method: panel_recursion`` to build the time table
from the covariance of successive time intervals. It supports native
``DiagonalA`` with nonnegative constant or spline-interpolated rates,
separable OU, Gaussian, Matérn-3/2 or damped-cosine temporal noise, and
optional constant white noise. Both lazy and explicit spatial grids use
the same time-table builder. Explicit responses and custom time kernels
can select ``auto`` or supply a closed form. A closed form takes precedence
over the table method.

If the time mesh cannot resolve the model within the panel budget, the
build raises with guidance to increase ``n_grid_t`` or use a known closed
form. The usual ``table_rtol`` still controls sampled interpolation error.
Lazy time splines are cubic. For a coarse grid the interpolation error
can require more nodes even when its physical samples are accurate.

Positive CARMA compression is available through ``sft_wick.ext.carma``.
For a native kernel, ``compress_temporal(temporal, tol=1e-8, max_modes=12)``
returns a callable temporal kernel and a real stationary state-space
representation. A conjugate pair and a double real pole both count as
two states. The Gaussian fit bounds the absolute temporal covariance
error over all lags and raises if it cannot certify the requested error.
The Matérn-3/2 and damped-cosine paths recover their exact rational
representations. Higher odd-derivative jumps are available even when the
first derivative is continuous.

Use the returned kernel with ``SeparableTranslation`` and give
``System.propagators`` the callable from
``compressed.covariance(gamma, spatial, t_min=..., sigma2=...)`` as its
``c_closed_form``. Enable ``c_closed_form_vectorized=True`` for batched
queries. The covariance callable supports constant nonnegative diagonal
damping and optional constant matrix or scalar white noise.

For custom tabulated spectra, ``compress_spectrum`` takes nonnegative
angular frequencies and two-sided power spectral densities, plus an
explicit positive frequency scale. Its stable rational continuation
has a nonnegative spectrum. The final fit is checked at the supplied
frequencies. Its maximum absolute spectral error divided by the sample
peak is reported as ``sample_rel_error``. The fit raises if it cannot
meet ``sample_rtol`` (default ``0.01``) within the mode budget. The
unknown spectrum between samples and outside the supplied band is
unconstrained.

Choose ``sweep.method: exact`` for static couplings with constant diagonal
drift, native exponential-temporal covariance and optional constant white
noise. Use direct built-in C lookup (``c_closed_form: auto`` or ``ou_cse``,
with ``c_closed_form_only: true``). This method integrates exponential
polynomials on the causal time regions. Use ``sweep.reuse_integrands: true``
to share static coupling preparation across the grid. The reported
quadrature error is zero because there is no quadrature rule. Arithmetic still rounds. In
Python, ``t_final=float("inf")`` gives the equal-time stationary limit
when all drift decay rates are positive and all external times are fixed
at the final time.

For long damped histories, Python also offers a fixed-node rate-graded GL
rule. It concentrates nodes near the causal upper bound of each time
variable and uses the usual smooth pieces and their Jacobians.

.. code-block:: python

   from sft_wick.ext.graded_gl import RateGradedGL

   result = expansion.evaluate(
       propagators, positions=positions, t_final=100.0,
       external_times={"x": 100.0, "y": 99.3},
       method="gauss_legendre", n_gauss=RateGradedGL(30),
   )

The graded map applies to moments with closely spaced fixed physical
times, static positive diagonal damping, and direct built-in exponential
or Matérn-3/2 covariance without an initial covariance term. Short windows
and unsupported geometry retain the same number of fixed GL nodes.
Increase the node count in a second call to check convergence for a new
model. Use elapsed time coordinates if the absolute clock cannot resolve
the graded nodes.


.. tip::

   **Gauss-Legendre is not Gaussian/exponential-only.** It gives
   exponential convergence on **any function analytic on the
   integration domain**: polynomials, rationals, exponentials,
   trigonometrics, products and compositions thereof.

   When the integrand is only **piecewise** analytic (e.g. an
   ``|λ1 − λ2|`` cusp on the diagonal of κ²), splitting the
   domain along the non-smooth boundary recovers full GL
   convergence on each piece. The package's
   ``c_method='gauss_legendre'`` does this split automatically for
   the C table.  ``sweep.method='gauss_legendre'`` does it for the
   diagram's time domain, where a kinked C (white noise, a κ² with a
   ``|Δt|`` cusp, or a closed-form C that declares ``has_diagonal_kink``
   or shows the jump to the probe) or a vertex with several ψ legs at one time
   kinks the integrand, and keeps exponential convergence.  A kink
   inside a coupling callable, such as a ``min`` over partner times in
   an R-contracted cumulant, is split when declared by
   ``has_coincident_time_kinks`` or found by the numerical probe (see :ref:`declaring-kinks`).

   GL is **not** the right tool for: (a) discontinuous
   integrands, (b) high-frequency oscillations (need Filon or
   Levin), (c) integrable singularities like :math:`1/\sqrt{x}`
   (need Gauss-Jacobi or tanh-sinh). None of these arise in
   typical sft-wick diagrams; the standard exp / Gaussian /
   Legendre kernels are all GL-friendly, except a Gaussian kernel far
   narrower than the node spacing, which is not split and converges
   algebraically (6e-3 at ``n_gauss = 8`` and ``sigma_t = 0.05`` on
   ``T = 3``).

Decision matrix:

.. list-table::
   :header-rows: 1
   :widths: 24 18 22 36

   * - Layer
     - Method
     - Best for
     - Trade-off
   * - ``propagators.c_closed_form``
     - ``auto`` (default)
     - Diagonal constant drift with separable translation noise and an
       exponential, Gaussian, Matérn-3/2 or damped-cosine temporal kernel.
       Constant white noise can be added.
     - The Gaussian uses an erfcx expression and a short-interval
       lag integral when stationary subtraction loses precision.
       With ``matern32``, the decay rate is :math:`\sqrt{3}/\sigma_t`.
       With ``damped_cosine``, ``omega`` is the angular frequency.
   * - ``propagators.c_method``
     - ``auto`` (default)
     - Any κ² when no closed form applies, a user callable included
     - Gauss-Legendre with the node count refined until the rule is
       converged at 23 probe cells of the table: the extreme cells, the
       diagonal and both sides of the lag (20 → 30 → 45 → 68), so
       6-30 ms / cell.  If no count converges, a Gauss-Legendre rule on
       panels halved towards the ends of each interval (about 1 s / cell,
       ``c_source`` says ``graded``), and ``dblquad`` with a warning if that
       does not converge either, as for a kink or a step inside the interval
       (about 30 s to reach the warning).  Two rules that agree can both
       miss a feature narrower than their node spacing, so a sharp feature
       at a known place is better given a closed form, and a spike on the
       diagonal narrower than about ``1e-8`` of the horizon is better
       written as white noise.
   * -
     - ``gauss_legendre``
     - Piecewise-analytic κ² (single ``|Δt|`` cusp on the diagonal)
     - Fixed ``c_n_gauss`` nodes, ~6 ms / cell at 20; accuracy
       degrades with ``(γ + 1/σ_t) t_max`` (1e-12 at ``t_max=15``,
       2e-2 at 100 for demo1's kernel), so prefer ``auto``
   * -
     - ``dblquad``
     - An adaptive rule on request, with no convergence check: it can be
       wrong by any factor on a kernel far narrower than the interval
     - 7 ms / cell at ``t_max ≈ 5`` rising to ~200 ms at 100 (the
       rectangle is split at the diagonal cusp; un-split it was
       74-245 ms and only ~2e-6 accurate)
   * - ``sweep.method``
     - ``qmc_vectorized`` (default)
     - High-d diagrams (``d ≥ 6``), a kink the package cannot see (an undeclared one inside a coupling callable), or when stochastic error bars are wanted
     - ``~ 1/√n_samples`` bias decay; can severely under-resolve narrow peaks at large ``t_final``; not split at kinks
   * -
     - ``gauss_legendre``
     - Smooth integrands at ``d ≤ 5`` (the typical sft-wick case), and kinked-C, several-ψ-leg or declared coupling kinks, which it splits out against another time or against a fixed external one (:ref:`declaring-kinks`)
     - **Exponential convergence** in ``n_gauss``; deterministic; cost ``n_gauss^d`` per piece (2 per kink pair or cut, up to ``k!`` for ``k`` mutually unordered times)
   * -
     - ``nquad``
     - Adaptive 1-3D fallback when GL nodes are insufficient
     - Slow; split at kinks like ``gauss_legendre``; a callable coupling is evaluated once per quadrature point and symbol, so cost grows with the adaptive subdivision
   * -
     - ``qmc`` / ``qmc_scalar``
     - Compatibility / single-sample debugging
     - Slow scalar Python loop; not for production sweeps

Every ``sweep.method`` accepts a matrix-valued R (``DiagonalA`` with
component-dependent rates, ``ExplicitR(iso_R=False)``).  The batched
methods select R's component entries per index assignment on the whole
batch of nodes, as they do for C.  Before, ``gauss_legendre`` and
``qmc_vectorized`` raised ``NotImplementedError`` for a matrix R, and only
``qmc`` / ``qmc_scalar`` and ``nquad`` evaluated it.

User-Python hooks
~~~~~~~~~~~~~~~~~

The YAML block can defer to user Python in eight places.  Each loads
a callable from a ``.py`` module relative to the YAML file and
registers it for joblib's worker-safe by-value module loading, so it
composes cleanly with any of the ``n_jobs > 1`` knobs.  The folder of the
module goes at the end of ``sys.path``, after the standard library, so a
worker started after the load finds what the module imports from it.  A
worker kept from an earlier pool holds the path it started with.
``PYTHONPATH`` stays as it was.  A worker started in the folder itself reads
that folder first while it starts, so a ``random.py`` there stops it.  The
keys are:

.. list-table::
   :header-rows: 1
   :widths: 36 22 42

   * - YAML key
     - Callable signature
     - Purpose
   * - ``system.linear.gamma_module``
     - ``γ(t) → ndarray(N,)``
     - Time-dependent linear drift (replaces ``linear.gamma`` under ``linear.type: diagonal``)
   * - ``system.linear.R_time_module``
     - ``R_time(t1, t2) → float`` or ``→ (N, N)`` (matrix; opt-in via ``linear.iso_R: false``)
     - Closed-form ``R`` (escape hatch via ``linear.type: explicit``; bypasses the γ-spline cache)
   * - ``system.noise.kappa2.type: callable_module``
     - ``κ²(n1,t1,n2,t2) → (N, N)``
     - Non-separable noise correlator (replaces ``separable_translation``/``separable_rotation``)
   * - ``system.noise.kappa2.<block>.type: custom``
     - ``κ(Δt) → float``, ``κ(r) → float`` or ``κ(cos θ) → float``
     - One kernel of a separable κ² outside the built-in families (demo 3's spatial envelope, a sum of exponentials); ``module`` + ``attr``, whose default is the block's own name
   * - ``system.noise.sigma2.type: callable_module``
     - ``σ²(n1,lam,n2) → (N, N)``
     - Spacetime-varying δ-correlated white-noise impulse (the alternative to ``sigma2.type: constant``)
   * - ``system.vertices[].coupling_module``
     - ``F(n,t) → (N,)*n_legs``
     - Spacetime-dependent local F (rare; ``coupling`` literal is the common case)
   * - ``system.nonlocal_vertices[].coupling_module``
     - ``κ^(m)(n_list,t_list) → (N,)*m`` (per-sample) **or** ``κ^(m)(n_2d,t_2d) → (n_samples,)+(N,)*m`` (vectorised; opt-in via ``coupling_vectorized: true``). With ``already_R_contracted: true`` the callable returns the partner-time R-contracted ``κ^(m)_R`` and sft-wick skips the m leg-time integrations.
     - Spacetime-dependent non-local coupling (e.g. demo2's :math:`\kappa^{(3)}`)
   * - ``propagators.c_closed_form_module``
     - ``C_fn(n1,t1,n2,t2) → (N,N)``  or vectorised ``(n,N,N)`` (opt-in via ``c_closed_form_vectorized: true``)
     - Closed-form C lookup (skips dblquad / GL entirely)

Parameter scans from the shell
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--override key=value`` sets a key of the config.  The value is read
by the YAML loader of the config file, so ``1e3``, ``off`` and ``017``
mean what they mean in a file, and ``none`` is the string ``none``
where a file would read it so.  A value that reads as a list or a
mapping stays a string, and so does an empty value or one that is only
a comment, so an unset variable in ``key=$VALUE`` deletes nothing;
``null`` and ``~`` read as null.  Nothing goes through ``eval``.  The
key is read against the schema, not the
file: a key the file leaves out is set, and a mapping on the way that
the file leaves out (``system.noise.sigma2`` in
``--override system.noise.sigma2.amplitude=0.01``) is created, as
writing the key into the file would.  A key of a ``type`` variant
follows the ``type`` in the file, or one set by an earlier override.
An override cannot add a list entry.  It changes only the path it
names: a list or mapping the file shares through a YAML alias or a
``<<:`` merge keeps its value at its other paths.

.. code-block:: bash

   # vary one knob over a list
   for seed in 0 1 2 3 4 5; do
       sft-wick run demo1_config.yaml \
           --override "sweep.seed=$seed" \
           --override "output[0].path=results_seed$seed.md"
   done

   # bump GL precision for a high-t_f sweep
   sft-wick run demo2/L2/config_FK.yaml \
       --override sweep.n_gauss=12

   # start the time integration at 0.5, a key the file leaves out
   sft-wick run demo1_config.yaml --override system.t_min=0.5

   # validate without running
   sft-wick run demo1_config.yaml --dry-run

Checking a config
~~~~~~~~~~~~~~~~~

.. code-block:: bash

   sft-wick validate demo1_config.yaml               # parse, build the System
   sft-wick validate demo1_config.yaml --print-resolved
   sft-wick run demo1_config.yaml --print-resolved   # print it, then run
   sft-wick schema > sft-wick-config.schema.json

``sft-wick validate`` parses the config, applies any ``--override``,
builds the :class:`~sft_wick.workflow.system.System` and makes the checks
:func:`~sft_wick.workflow.config.run_workflow` makes before the
expansion: the observable against the system (its field, component
index and, at interacting orders, spatial labels), the component tuples
against the observable, the point names against the sweep's columns,
the ``sweep.orders`` against ``expand.orders``, the spatial grid keys,
one parallel layer, ``diag_R`` and ``diag_C`` against the system, the
sweep axes (an empty axis, a repeated value, positions the run cannot
combine, a point both pinned and integrated), the columns a ``plot`` names,
the paths the run writes to, the nodes a C table needs, the sweep's times and
positions against the C table and its times against the spline behind R
(:ref:`table-limits`), and the closed-form C flags, importing the
closed-form C module as the run does.
So it also reports what only the build checks (a kernel parameter that is
not positive, a module without the attribute named).  A key the run does
not read is not range-checked: ``sweep.seed`` under ``gauss_legendre``, or
``propagators.t_max`` under ``c_closed_form_only``.  ``sft-wick run`` makes
the same checks first.

``sft-wick validate`` runs no expansion.  It finds the points a response
propagator joins, which take one position, from one pairing per R assignment,
of the observable at order 0 and of the observable with its vertices at each
selected order above 0.  The second walk runs only when two points of the grid
are apart and the observable has a response leg or a local vertex has two.
Its cost is the number of R assignments, and the pairings among the leftover
physical legs add nothing.  The position check compares every shape on each
axis with those on the other axes; alternatives on the same axis need not
broadcast with each other.  Two checks need the diagrams of the interacting
orders: a ``sweep.vertex_types`` label, and joined points under
``target: connected``, where the C pairings decide which diagrams stay.
``sft-wick run``, with or without ``--dry-run``, makes them after the
expansion, before the propagator table, with exit status 2 and the same
one line.  Some failures show only where they happen, such as a number
that is finite in the file and overflows in an integrand, a directory the
process may not write to, or a table too large for memory.

``--print-resolved`` prints the config in the layout of the file with
the value the run uses for every key: defaults filled in, derived
values shown (``propagators.n_grid_t`` from ``propagators.dt``), and a
coupling module replaced by the callable loaded from it.  It is a
record of a run, not a file to load again.

``sft-wick schema`` prints a JSON Schema (draft 2020-12) of the config
files: the keys of every block, their value types, enumerations and
defaults, and the keys a block requires.  Editors and tools that read
JSON Schema can check a file with it.  Rules that tie two keys
together (``dt`` or ``n_grid_t``, one coupling source per vertex) are
checked by the parser only, so the parser decides.  The schema takes
the spellings of a flag the parser reads (``yes``, ``on``, ``1``),
and numeric strings at the keys that read them.

A config the parser refuses ends the command with exit status 2 and
one line on standard error:

.. code-block:: text

   sft-wick: config error [unknown_key] system.t_mni: unknown key; did you mean 't_min'?

The code in brackets is one of ``unknown_key``, ``unknown_point`` (a
``sweep.positions_grid`` name the observable does not use),
``duplicate_key`` (a key written twice in one mapping, or in a
mapping merged in with ``<<:``, which YAML would read as the last
value; to merge two mappings write one ``<<`` with a list, in which the
earlier wins a key they share, so ``<<: *a`` and then ``<<: *b`` is
``<<: [*b, *a]``), ``invalid_value`` (any other refusal, among them a file
whose merges would add more than 10\ :sup:`6` pairs, repeats included, which
is stopped before PyYAML lists them, a file whose aliases add more than
10\ :sup:`6` values to what it writes, or one nested past 100 levels, both
stopped before anything walks the value), ``override_syntax``,
``override_path`` (an override through a value or past the end of a
list) and ``read_error`` (a file the config names cannot be read, or a
module it names cannot be imported or lacks the attribute).  Every error
about a value names its key.  The config file itself has no key: one that
cannot be opened or that YAML cannot read gives ``read_error`` and the
reason, which can be a syntax error, its encoding, a value YAML cannot
read such as ``!!int x``, or nesting too deep.  The suggestion lists
every valid name at the smallest edit distance, so a single misspelling
always lists the name meant.

In Python, :func:`~sft_wick.workflow.config.load_workflow_config` and
:func:`~sft_wick.workflow.config.check_before_run` raise
:class:`~sft_wick.workflow.config.ConfigError`, a ``ValueError``, with the
same ``code``, ``path`` and ``suggestions``.  It keeps the type the error
had before it had a code: an override error is also a ``KeyError``, a
value of the wrong type a ``TypeError``, a module that cannot be read an
``ImportError`` or an ``OSError``, and a module without the attribute an
``AttributeError``.  A config file that cannot be opened raises
``OSError`` and one YAML cannot read raises ``yaml.YAMLError``.

A flag is read from the words ``true`` and ``false`` (also ``yes`` and
``no``, ``on`` and ``off``, ``1`` and ``0``); any other value is
refused, so a quoted ``"false"`` reads as false.

A misspelling can give another key of the same block.  The parser
refuses each such case: a key written twice when the block holds the
other key already, a missing required key (``t_max`` written as
``r_max``), a spatial grid key the run would not read (``n_grid_t``
written as ``n_grid_r``), a plot without ``x``.  One pair is not
refused: ``iso_R`` and ``iso_C``, and likewise ``diag_R`` and
``diag_C``, when only one of the two is in the file.  Each states a
simplification; :meth:`~sft_wick.workflow.system.System.expand` refuses one
whose condition fails, and switching one off keeps the value, so such
a misspelling stops the run or leaves the number unchanged.

With ``SFT_WICK_STRICT=0`` in the environment, an unknown key in the
file is reported as a one-line warning and ignored, as releases before
0.7.0 ignored it; overrides stay strict.  The setting is meant for
moving old configs over and will be removed in a later release.

.. _homogeneity-modes:

Homogeneity modes
-----------------

With constant or absent white noise, the smooth covariance kernel
determines ``System.homogeneity`` and the spatial cache.

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - ``Kappa2`` variant
     - ``System.homogeneity``
     - Spatial cache path
   * - ``SeparableTranslation``
     - ``"translation"``
     - 1-D separable; ``precompute_C_table_translation``
   * - ``SeparableRotation``
     - ``"rotation"``
     - Radial + Legendre; ``precompute_C_table_rotation``
   * - ``GeneralKappa2``
     - ``"general"``
     - Full 2-D spatial; ``precompute_C_table_general``

A ``CustomImpulse`` can give different variances at different positions.
It now selects ``"general"`` by default, even for a homogeneous smooth
kernel. If an existing full-grid configuration uses ``r_max`` and
``n_grid_r``, set ``propagators.homogeneity: translation`` explicitly
when both kernels depend on separation alone. For ``n_grid_cos``, set
``propagators.homogeneity: rotation`` when both depend only on the
angular separation. Otherwise remove these grid settings to use the
general lazy cache.

Explicit lookup reuse and contraction order
-------------------------------------------

The ``sweep`` YAML block and :meth:`~sft_wick.workflow.Expansion.evaluate` /
:meth:`~sft_wick.workflow.Expansion.sweep` accept
``propagator_cache_bytes``, ``propagator_cache_contract``,
``contraction_backend`` and ``contraction_max_bytes``. Defaults preserve the
ordered evaluator and disable lookup caching. See :doc:`resources` for the
fixed-model promise, admitted dense and original-factor subsets, memory boundaries and complete
result comparison. These options do not change sampling or quadrature nodes.

``contraction_backend: einsum`` and ``contraction_backend: factorized``
evaluate each static diagram's sum over component assignments in pairwise
contractions instead of one assignment at a time; ``factorized`` contracts
the original coupling tensors of each monomial and does not build the
coefficient tensor. Their results lie within the error bound stated in
:doc:`resources`, which the ordered fold also satisfies, and differ from the
ordered results in the last bits. A diagram call runs on the ordered fold
when a backend cannot keep that bound, would raise a different error, or is
estimated to be slower; small diagrams therefore keep the ordered fold.
``factorized`` prepares a sum of monomials only when no two monomials have
opposite signs at any component assignment, because monomials that cancel
would break the bound. A sum it does not prepare, and the first call of a
prepared one that declines, first materialize the coefficient tensor. That
raises ``ValueError`` before allocating when the payload it needs exceeds
``contraction_max_bytes``. The payload is at least 32 bytes per coefficient
entry for a sum it does not prepare, and the coupling snapshot plus the
coefficient for a prepared call that declines, in both cases with a 256 KiB
reserve, so a budget below 256 KiB always raises there, where ``ordered``
and ``einsum`` return a value; see :doc:`resources`. On a 330-diagram test set at 1024 to 65536 samples,
``einsum`` ran on 204 to 310 of the diagrams and its static contraction was
2.2 to 103 times faster; ``factorized`` ran on 2 to 4 of them, 2.8 to 118
times faster, the other coupling sums having monomials of opposite sign.
The end-to-end gain is smaller (0.95 to 1.85 times the ordered speed in the
measured runs) because most of an evaluation is spent outside the static
contraction. :doc:`resources` lists the admission rules, the cost rule, the
workspace budget and the measured speeds.

Persisted propagator tables share only supported, unchanged native linear and
noise identities. Complete array bytes are keyed; explicit response and user
closed-form callbacks bypass shared disk caching. Their arbitrary external
state cannot be automatically identified. Query-local lookup caching remains
controlled by its separate ``fixed_model`` promise.
