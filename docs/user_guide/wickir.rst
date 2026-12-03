WickIR
======

WickIR is a JSON representation of a single
:class:`~sft_wick.perturbation.DiagramTerm`. It preserves the exact rational
coefficient, the coupling expression tree, the propagators and their ordered
endpoints, component sums, integration variables, equal-time aliases, and
absorbed response edges.

.. code-block:: python

   import json
   from sft_wick.ir import from_ir, ir_digest, to_ir

   expansion = system.expand(["phi_a(x)", "phi_b(y)"], orders=2, iso_C=False)
   diagram = expansion.diagrams(2)[0]
   record = to_ir(
       diagram, target=expansion.target, t_min=system.t_min,
       iso_R=system.iso_R, iso_C=False,
   )
   payload = json.dumps(record)
   restored = from_ir(json.loads(payload))
   assert restored == diagram
   digest = ir_digest(record)

``from_ir`` restores the diagram while the record retains the surrounding
conventions and optional call data. For an isolated term, the default time
origin is zero, the default target is ``moment``, and null isotropy flags
denote unspecified provenance. Pass the flags used at expansion time to
document an override. Numerical R and C kernels and coupling values are
bound by the caller.

Standalone verification
-----------------------

The source distribution and repository include ``validation/wickir_eval/``,
an independent implementation that checks WickIR structure and can replay
supported quadrature records using NumPy. It checks the structural report
before replay. Grouped or delayed v1.1 records are outside its supported
scope. The installed wheel supplies the transport API and the numerical
plans below.

Point-bound Gauss–Legendre plans
--------------------------------

Bind ordinary WickIR records to one observation point to obtain an ordered
array with one fixed-order Gauss–Legendre estimate per input diagram. The
runtime plan holds the physical clock bounds, the ordered covariance kink
regions and the static coefficients. WickIR remains the serializable graph.

.. code-block:: python

   from sft_wick.ext.wickir_gl import compile_wickir_gl, evaluate_wickir_gl

   t_final = 2.1
   records = [
       to_ir(term, target=expansion.target, t_min=system.t_min)
       for term in expansion.diagrams(2)
   ]
   props = system.propagators(t_max=t_final, c_closed_form_only=True)
   plan = compile_wickir_gl(
       records, propagators=props, couplings=system.build_coupling_values(),
       components={"a": 0, "b": 1}, positions={"x": 0.0, "y": 0.7},
       t_final=t_final, n_gauss=16,
   )
   rows = evaluate_wickir_gl(plan)

The plan covers static field-only moments with real phase-adjusted
coefficients, scalar positions and all observation clocks pinned at
``t_final``. Fixed-order GL estimates have no numerical error estimate.
NumPy uses the bound native propagator cache. With ``sft-wick[jax]``
installed and binary64 enabled, ``sft_wick.jax.evaluate_wickir_gl(plan)``
recomputes the propagator factors on the device. It supports native
direct closed-form covariances with diagonal constant drift, exponential
colored noise, Gaussian or exponential spatial envelopes, and constant
dense white impulses. Use the NumPy evaluator for propagated initial
covariance or when XLA rejects intermediate factors or weighted
contributions outside its supported binary64 range.

For a direct pure-colored covariance, a spatial sweep at a fixed time
can reuse the collocated XLA integrals. Each diagram is rescaled by the
product of its C-edge spatial factors. Use records without bound positions
and diagrams with sign-consistent nonzero coefficients.

.. code-block:: python

   from sft_wick.jax import evaluate_wickir_gl_positions

   rows_by_position = evaluate_wickir_gl_positions(
       records, propagators=props, couplings=system.build_coupling_values(),
       components={"a": 0, "b": 1},
       points=[{"x": 0.0, "y": 0.5}, {"x": 0.0, "y": 0.7}],
       t_final=t_final, n_gauss=16,
   )

Differentiable Gauss–Legendre evaluation
----------------------------------------

Install ``sft-wick[jax]`` and set ``JAX_ENABLE_X64=true`` before importing
JAX. The optional backend lowers a collection of WickIR terms to a fixed
Gauss–Legendre rule with traceable physical parameters. This path covers a
zero-field initial condition, constant diagonal drift, exponential time
noise with a Gaussian spatial envelope, dense constant white noise, and
one bare local quadratic coupling named ``F``. It supports zero to two
vertices, scalar pinned positions, and a common external time
``t_final >= t_min``.

.. code-block:: python

   import jax
   import jax.numpy as jnp
   from sft_wick.ir import to_ir
   from sft_wick.jax import OUParameters, lower

   # system uses the supported model and has two field components.
   expansion = system.expand(
       ["phi_a(x)", "phi_b(y)"], orders=[2],
       iso_R=False, diag_R=True, diag_C=False,
   )
   positions = {"x": 0.0, "y": 0.7}
   program = lower(
       [to_ir(term, t_min=system.t_min, positions=positions,
              iso_R=False, iso_C=False, n_components=2)
        for term in expansion.diagrams(2)],
       components={"a": 0, "b": 1}, n_gauss=12,
   )
   theta = OUParameters(
       jnp.array([0.83, 1.21]), 0.4, 0.6, 0.9,
       jnp.array([[0.50, 0.20], [0.20, 0.35]]),
       jnp.array([[[0.30, -0.25], [0.10, 0.20]],
                  [[-0.15, 0.35], [0.40, -0.20]]]),
   )
   value, time_derivative = jax.jit(jax.value_and_grad(program.value, argnums=1))(
       theta, 2.1,
   )
   batch = jax.jit(jax.vmap(program.value, in_axes=(None, 0)))
   values = batch(theta, jnp.array([1.9, 2.1]))

Use ``iso_R=False`` while generating the terms to retain the component labels
needed to vary each drift rate, even when all rates are equal at the
reference point. Use ``diag_C=False`` while generating terms for the full
covariance parameter family. WickIR records the surviving routes and does
not carry the ``diag_C`` pruning decision. The backend binds the
**bare** tensor ``F`` in ``OUParameters`` and applies the local MSR phase
internally. Supply a symmetric positive semidefinite ``S``. Vary its two
off-diagonal entries together when differentiating with respect to one
physical covariance parameter.

Use finite normal binary64 values or exact zeros for the parameters and
evaluation times. The backend returns NaN for subnormal inputs or elapsed
times that flush to zero on the device. Rescale those models before
evaluation. A subnormal start time is rejected at lowering. Finite normal
inputs alone do not ensure that quadrature coordinates, intermediate
diagram products, and their derivatives stay within the device's range.

The compiler freezes the causal domain and splits the internal C time
diagonal wherever it cuts an otherwise square domain. The runtime scales
the quadrature times and weights by the elapsed time, so derivatives include
the motion of the integration boundary. A recorded ``t_final`` is example
metadata. ``program.value`` takes the runtime observation time explicitly.
Other model families, swept or independently fixed external times, and
grouped or shifted measures require other evaluators.

Fixed-parameter time sweeps
---------------------------

When only the common observation time varies, specialize the same GL
program with ``lower_fixed_ou``. It combines the response and covariance
factors into a finite sum of exponentials at the frozen GL nodes. The CPU
option ``fast_compile=True`` reduces first-call compilation time.

.. code-block:: python

   from sft_wick.jax import lower_fixed_ou

   fixed = lower_fixed_ou(program, theta, time_bounds=(1.6, 2.3),
                          fast_compile=True)
   values = fixed.sweep(jnp.linspace(1.6, 2.3, 200))

The specialization requires positive drift rates, separated color and
drift decay rates, and a prescribed time interval strictly after
``t_min``. Extreme arithmetic or cancellation raises an error. The
generic ``program.value`` supplies the differentiable parameter path,
including at an OU resonance.

Differentiable response tables
------------------------------

``sft_wick.jax.lower_response`` lowers a native ``TabulatedR`` separately
from the closed-form diagram program. Replacing the nodal amplitudes
updates the not-a-knot spline without changing its grid. Use
``prepare(values)`` inside a JAX transform when several calls share the
same new amplitudes.

.. code-block:: python

   from sft_wick.jax import lower_response

   response = lower_response(table)  # table is a TabulatedR
   at_nodes = jax.jit(lambda values: response(0.8, 0.4, values=values))
   gradient = jax.grad(at_nodes)(jnp.asarray(table.values))

The traceable response enforces strict retardation and yields NaN for an
invalid causal query. It requires normal binary64 inputs and rejects a
causal response in the subnormal range to avoid platform-dependent
flush-to-zero rounding. The interval below the first node follows the linear
amplitude continuation of ``TabulatedR``. If the model derives C from R,
evaluate that C with the new response before differentiating a moment.

``ExplicitR``, ``GeneralKappa2``, ``CustomImpulse``, and a user
``c_closed_form`` callback can opt in to array-namespace binding. Declare
``sft_wick_xp = True`` on the callable and accept an ``xp`` keyword.
The normal workflow supplies NumPy. Bind JAX explicitly when building an
``ExplicitR``, ``GeneralKappa2``, or ``CustomImpulse`` callable for
use in a JAX computation.

.. code-block:: python

   from sft_wick import ExplicitR

   def response(t, s, *, xp):
       return xp.exp(-(t - s))

   response.sft_wick_xp = True
   spec = ExplicitR(response, vectorized=True)
   response_jax = jax.jit(spec.build_R_callable(xp=jnp))

A directly called ``ExplicitR`` evaluates its raw response. The diagram
integrator supplies the retarded mask. Array-namespace binding leaves
custom callback provenance and disk-cache eligibility to the existing
workflow rules.

Format
------

* ``schema`` is ``"wickir/v1"`` for ordinary terms and ``"wickir/v1.1"`` for
  terms with grouped vertices, fixed delays or explicit time deltas.
* ``diagram`` holds the inputs needed to reconstruct the term. The
  ``propagators`` list includes absorbed R edges and their component
  indices. Component labels are strings, with ``"1"`` denoting the first
  literal component and null denoting an index-free propagator leg.
  Each ``r_absorbed_pairs`` item has the same physical-then-response
  endpoint order. Each ``equal_time_aliases`` item maps an internal
  label to its time representative. The ``vertex_types`` array contains
  source templates for multiplicity terms. Each entry is an ordered
  point list paired with
  ``[name, local, equal_time, already_R_contracted, fields, leg_symmetry]``.
  Each ordered field is ``[name, role, n_components]``.
* ``conventions`` describes expansion, numerical, and time conventions.
  ``response_phase`` controls display. The raw numerical diagram includes
  :math:`(-i)^{n_\mathrm{response}}`, with an additional
  :math:`i^{n_\mathrm{external\_response}}` rotation when projecting the
  observable to real values. R is retarded with :math:`\Theta(0)=0`.
  Absorbed R edges join spatial groups and identify times while their
  numerical R factor is one. With ``iso_C=True``, the scalar value is the
  common diagonal entry. Explicit component deltas remain in the coupling
  expression.
* ``spatial_structure`` records direction groups and causal orderings from
  the production analyzer. A separate evaluator should derive these from
  the diagram before checking them against this field.
* ``evaluation`` holds the supplied positions, fixed external times and
  ``t_final``, with null for omitted inputs. The optional refusal record
  contains a stable ``code``. For example, two external points of the
  same R group at different coordinates produce
  ``r_group_position_conflict``. Pass the cache's ``n_components`` to
  check absorbed R indices. With two or more components, an absorbed R
  edge with two different explicit component indices produces
  ``invalid_absorbed_r_indices``. The production evaluator skips this
  check with one component. If the dimension is omitted, the same
  mismatch appears as ``conditional_rejection`` with
  ``min_n_components: 2``. The checks also cover swept and pinned time
  point names and conflicts. Model and backend checks require their
  respective numerical inputs.

Bind MSR-adjusted coupling tensors when evaluating a record. ``bare_to_msr`` records
the convention used to obtain them from a System's bare inputs. For
example, a local drift receives :math:`-i` and a nonlocal cumulant of rank
:math:`m` receives :math:`-i^m/m!`. Callers using
:meth:`~sft_wick.workflow.system.System.build_coupling_values` already have
the adjusted values.

External times default to ``t_final`` and allow per-point overrides.
``integrate_over`` lists swept external labels, with ``"all"`` for every
external point and null for none.  A sweep with ``functionals`` records its
time-weighted legs here; the weights and read-out coefficients are not part
of WickIR. The integration interval starts at
``t_min``. ``swept_external_ceiling`` sets the upper bound for swept
external times to ``t_final``. ``integration_ceiling`` gives the global
upper bound for internal times as the latest of ``t_final`` and the pinned
times. Causal R ordering can further restrict either range. Earlier v1
records leave the external ceiling implicit and remain readable.

An expression node's ``type`` key identifies its arguments.

.. list-table::
   :header-rows: 1

   * - Type
     - Arguments
   * - ``rational``
     - ``numerator``, ``denominator``
   * - ``symbol``
     - ``name``, ``indices``, ``spatial_args``, ``local``
   * - ``propagator``
     - ``kind``, ``index_left``, ``index_right``, ``spatial_left``, ``spatial_right``
   * - ``sum``, ``product``
     - ``terms`` or ``factors``
   * - ``sum_over_index``
     - ``index_name``, ``dimension``, ``body``
   * - ``integral_over``
     - ``variable``, ``body``
   * - ``kronecker_delta``, ``dirac_delta``
     - ``index1`` and ``index2``, or ``arg1`` and ``arg2``
   * - ``time_delta`` (v1.1)
     - ``point``, ``anchor``, ``lag``
   * - ``imaginary_unit``
     - None

The digest covers the complete JSON record, including the numerical
context when present. The workflow's on-disk expansion cache has a
separately versioned key based on the action, observable, and expansion
settings. A change to the coupling values or kernel parameters can reuse
the same expansion while numerical evaluation uses the current system.

Typed diagram identities
------------------------

``diagram_ids(diagram)`` gives stable IDs for the typed spatial graphs that
a term represents. Each identity keeps external labels, directed R edges,
unordered C edges, coupling names and ordered leg incidence, equal-time
groups and R absorption. For the same source template information,
renaming internal labels or changing component routing and numerical
coefficients preserves the graph IDs. Use ``ir_digest`` to identify the
complete serialized diagram.

A default symbolic term can collect several typed graphs into its coupling
sum. Use ``routing="multiplicity"`` in both expansion engines when comparing
one row per typed orbit and preserve the original field order and
dimensions. Older or collected terms whose source templates are unavailable
use the typed spatial information in their coupling expression. That
fallback and the full-template route use different identity inputs. The
built-in canonical search gives the same encoding across topology
grouping backends.

SymPy
-----

With the ``sft-wick[cas]`` extra installed, ``to_sympy(diagram)`` emits
the raw component-summed integrand. It includes the rational coefficient
and response phase. Grouped clocks and fixed delays appear as Dirac deltas
of the form :math:`\delta(t_\mathrm{point} - t_\mathrm{anchor} + \mathrm{lag})`,
where the lag is zero for a time-only group. The ``time:`` symbols name
the times of the corresponding ``point:`` labels. Absorbed R factors and
their time aliases are omitted. The caller applies those aliases together
with the causal time integration and the observable's final phase rotation.

``from_sympy`` translates the supported SymPy nodes back into a Wick
expression. Both functions also work on individual expression trees.
This bridge preserves the ordered argument lists of tensor and propagator
calls and uses native SymPy rationals, sums, products and deltas. Component
labels remain symbols with their original spelling, including numeric
labels such as ``'1'`` and ``'+1'``. For numerical binding, pass
``fixed_indices`` to ``to_sympy``. Values in that mapping are zero-based
and take precedence over the one-based literal interpretation of free
numeric labels. An empty mapping applies just the literal defaults.
Component sums keep their own bound indices. The JSON format carries the
full diagram and its integration context.

Grouped vertices and fixed delays
---------------------------------

A term with grouped field slots or a fixed delay uses ``wickir/v1.1``.
The diagram includes ``group_templates`` in the form
``[coupling_name, coordinate_labels, ordered_field_roles, group_ids, mode]``.
For ``spacetime`` each group has one coordinate. For ``time`` the slots keep
separate spatial coordinates and ``equal_time_aliases`` records the common
clocks. Each ``time_lags`` entry ``[delayed, anchor, lag]`` states that the
delayed point is evaluated at the anchor time minus the positive lag.
Typed graph identities include this direction, the lag value and the ordered
group incidence. Ordinary terms retain their v1 wire representation and IDs.
