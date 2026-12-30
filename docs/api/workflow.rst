``sft_wick.workflow``: High-Level Workflow API (L1 + L2)
===========================================================

The ``workflow`` subpackage is the user-facing layer.  To "declare
physics → expand → integrate → inspect", start with these types.  Drop
down to the raw API only when a concrete requirement demands it.

Top-level system object
-----------------------

.. automodule:: sft_wick.workflow.system
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

Optimised perturbation
----------------------

Use ``system.with_variational_shift(omega)`` with ``DiagonalA`` to
move a real diagonal rate into the bare response. The method adds
the same rate with the opposite sign to the physical drift as the
rank-two vertex ``W_opt``. All vertices in the shifted expansion
carry one power of the auxiliary parameter :math:`\delta`. At
:math:`\delta=1`, the shift and its compensating vertex cancel in
the SDE. A scalar shift applies to all components. A vector can shift
each diagonal rate independently.

The shifted object has its own propagators. Use it for both
``shifted.expand(...)`` and ``shifted.propagators(...)``. If you supply
a covariance through a closed form, use the shifted response in that
covariance. A cumulant whose kernel already includes the original
response must be supplied as a bare cumulant before applying a shift.

For a scalar constant shift, ``sft_wick.resum.select_fac`` chooses a
root of the last coefficient. ``sft_wick.resum.select_pms`` chooses a
zero of the supplied derivative of the truncated sum. For a static
shift :math:`\Omega` and coefficient :math:`c_k`, the sum's derivative
is the bare damping derivative of the last coefficient
:math:`\partial_{(\gamma+\Omega)} c_K` at fixed interaction tensors.
This follows because the derivative of the compensating vertex
cancels the response derivative one order lower. Use
``shifted.sensitivity(..., {"damping": ("gamma", 0)}, orders=[K])``
for that derivative in a one-component system.
Both selectors report whether the requested condition has a
resolved root on the queried interval.

For the scalar quartic SDE with zero initial state and white noise,
``sft_wick.resum.hartree_shift(gamma, g, variance_rate, t_min=...)``
gives the time-dependent shift for which the first-order variance
correction vanishes at every time. Pass that callable to
``with_variational_shift``. Set ``DiagonalA.t_max_cache`` and
``n_grid_cache`` to cover the requested times and resolve the varying
rate. Constant shifts keep the static response route.

Specification objects
---------------------

.. automodule:: sft_wick.workflow.specs
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

.. autoclass:: sft_wick.workflow.TabulatedC
   :members: digest, diagonal, t_grid

For :meth:`sft_wick.workflow.system.System.from_cumulants`, supply one
sequence of bare driving cumulants. See :ref:`driving-cumulants` for the
corresponding YAML and Python examples.

.. autoclass:: sft_wick.workflow.Cumulant

.. autoclass:: sft_wick.workflow.Continuous

.. autoclass:: sft_wick.workflow.EqualTime

.. autoclass:: sft_wick.workflow.FixedTime

.. autoclass:: sft_wick.workflow.InitialState
   :members: as_cumulants

.. autoclass:: sft_wick.workflow.GroupedVertex

.. autofunction:: sft_wick.workflow.ColouredMultiplicativeNoise

.. autoclass:: sft_wick.workflow.KramersMoyalVertex

Markov embedding
----------------

.. autoclass:: sft_wick.workflow.EmbeddedProcess

.. autoclass:: sft_wick.workflow.PronyMemory

.. autoclass:: sft_wick.workflow.ErlangDelay

.. autofunction:: sft_wick.workflow.embed_system

Expansion
---------

.. automodule:: sft_wick.workflow.expansion
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

Weighted legs and read-outs
---------------------------

The ``functionals`` argument of ``Expansion.evaluate`` and
``Expansion.sweep``; see :ref:`external-functionals`.

.. autoclass:: sft_wick.workflow.ExternalFunctional

.. autoclass:: sft_wick.workflow.TimeWeight

.. autoclass:: sft_wick.workflow.Readout

Propagators
-----------

.. automodule:: sft_wick.workflow.propagators
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

R-contracted non-local coupling
-------------------------------

.. automodule:: sft_wick.workflow.r_contracted
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

Propagator disk cache
---------------------

.. automodule:: sft_wick.workflow.cache
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

Result & SweepResult
--------------------

.. automodule:: sft_wick.workflow.result
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

YAML + CLI (L2)
---------------

.. automodule:: sft_wick.workflow.resources
   :members:

.. automodule:: sft_wick.workflow.resource_compare
   :members:

.. automodule:: sft_wick.workflow.version_compare
   :members:

.. automodule:: sft_wick.workflow.config
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

.. automodule:: sft_wick.workflow.schema
   :members: workflow_json_schema, override_target, resolved_config

.. automodule:: sft_wick.workflow.cli
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

Explicit numerical resource options
-----------------------------------

``Expansion.evaluate`` and ``Expansion.sweep`` expose these keyword options;
the YAML layer uses the same names under ``sweep``. The raw integration entry
points forward the same options to the integrand. Defaults retain the previous
evaluation path.

.. list-table::
   :header-rows: 1
   :widths: 28 22 50

   * - Option
     - Default
     - Contract
   * - ``propagator_cache_bytes``
     - ``None``
     - Nonnegative integer or null; zero/null disable. Positive budgets require
       ``propagator_cache_contract="fixed_model"``.
   * - ``propagator_cache_contract``
     - ``None``
     - Explicit fixed-model caller promise; callbacks/data are stable and
       lookup results depend only on arguments during the cache lifetime.
   * - ``contraction_backend``
     - ``"ordered"``
     - ``"ordered"``, ``"einsum"`` or ``"factorized"``; native static fusion is opt-in.
   * - ``contraction_max_bytes``
     - ``67108864``
     - Positive integer controlling array-payload admission. ``factorized`` also
       checks known native coefficient restoration and can raise before allocation.

The propagator cache owns its stored native arrays and returns independent
arrays on hits. Its byte cap covers retained key/array payloads, with Python
metadata, temporary copies and all other model/integration allocations outside
the cap. One serial sweep or evaluate call owns a cache lifetime. Workers use
independent task/batch-local caches and serialization clears active entries;
contents are not shared across invocations. Declaring ``fixed_model`` does not verify callback purity
or make mutable model data safe to change during evaluation.

``einsum`` and ``factorized`` evaluate each static diagram's sum over
component assignments as pairwise contractions. A result lies within the
error bound ``1.01 (m + q + A T) u S`` of the exact sum, which the ordered
fold also satisfies; ``S`` is built from the summed coefficient the ordered
fold uses, and ``q`` counts the rationals of one product that have no exact
float64 value, since converting each rounds once (``q = 0`` for ``einsum``,
whose exact sum starts from the float64 coefficient). An index-free R or C
enters as the float64 trace or ``c`` that NumPy computes, which every path
shares. A diagram call runs on the ordered fold when an input it reads, or
an entry the ordered fold multiplies and the
backend leaves out (by a zero of a diagonal C table, or before an R support
excludes the assignment), is not finite, a product could overflow or underflow,
a coefficient fails the ordered phase check, NumPy's underflow policy is not
``"ignore"``, the arrays the call allocates would exceed
``contraction_max_bytes`` at the largest total they reach at one time, a size limit
listed in :doc:`/user_guide/resources` is exceeded, the cost rule estimates
the backend to be slower, or, for ``factorized``, a summation index is carried
only by an R that the ordered fold reads as its trace or folds into the scalar
R product. A declined ``factorized`` call first materializes the coefficient,
which raises ``ValueError`` before allocating when its payload exceeds
``contraction_max_bytes``. ``factorized`` prepares a monomial,
or a sum of monomials that have no opposite signs at any component
assignment, from owned snapshots of the original coupling tensors; other
sums use the ordered preparation, after the same payload check, which
raises ``ValueError`` when the payload exceeds ``contraction_max_bytes``
(every budget below 256 KiB). Apart from that budget check, errors, inf
and NaN behave as on the ordered fold. Replacing package methods at run time is unsupported. See
:doc:`../user_guide/resources` for the bound, the admission and cost rules,
the measured speeds and executable YAML examples.

Reading the public ``coupling_array`` restores the original ndarray using the
existing ordered product and builtin sum evaluation, then disables fusion; that
read and scalar or unsupported batch fallback can exceed the configured budget
and raise. Rebuild with ``ordered`` or increase the budget when materialization
is intended. Unknown dynamic/custom shapes are outside this check. Native disk
propagator identities use full content; explicit or unversioned callbacks bypass
shared persisted tables. See :doc:`../user_guide/resources` for these contracts.
