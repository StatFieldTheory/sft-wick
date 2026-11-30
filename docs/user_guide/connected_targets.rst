Connected source targets
========================

``System.expand(..., target="connected")`` keeps the incidence-connected
contributions before component routing and diagram canonicalization when
incidence ownership permits; otherwise it filters each exact routing. The
default ``target="moment"`` retains the existing moment expansion::

    expansion = system.expand(
        ("phi_a(x)", "phi_b(y)", "phi_c(z)", "phi_d(w)"),
        orders=[0, 1, 2], target="connected",
    )

The same keyword is available on ``compute_moment`` and
``compute_moment_numerical``. The selected target is recorded on
``PerturbativeResult.target`` and ``Expansion.target``. Connected and moment
expansions use distinct cache keys; existing moment cache keys are unchanged.
In YAML use ``expand.target: connected``; the CLI summary displays the target.
Standalone numerical result tables and exports retain their existing schema
and do not carry this target metadata. Preserve the YAML/configuration or the
``Expansion`` alongside saved totals and label connected results explicitly.

What is connected
-----------------

Every occurrence in the observable list is a separate source insertion. Each
interaction vertex is one incidence node, including all legs of a nonlocal
input-cumulant vertex. Propagator pairs join these nodes. Retained graphs have
one connected component containing every insertion and every vertex; vacuum
components are excluded.

Neither shared component indices nor coincident coordinates merge source
insertions. Use distinct external labels at interacting orders and assign them
the same physical position through ``positions`` if needed. For example, four
physical fields at one point still request a fourth joint cumulant; they do
not request the variance of a composite ``phi**2`` observable. Composite
observable grouping is not part of this API. Empty connected observables are
refused.

The implementation first checks an exact necessary edge-count condition. It
then filters spatial representatives when each coordinate label has one
incidence owner. A coordinate label shared by an external occurrence and an
internal leg uses exact per-routing occurrence filtering. Equal-time
and absorbed-response aliases retain the original vertex incidence; filtering
takes place before those lowering operations. Signed coefficients,
multiplicities, ordered tensor slots and MSR phases are preserved.

:func:`~sft_wick.perturbation.compute_moment` and
:func:`~sft_wick.perturbation.compute_moment_numerical` name the vertex points
and indices around the observable's labels (see
:class:`~sft_wick.indices.IndexContext`), so an external label such as ``y_0``
is never also an internal one and the shared-label filtering is reached only
by callers that build their own vertex instances.

Normalization and interpretation
--------------------------------

Under a centered Gaussian free functional and a factorizing action/integration
domain, the linked-cluster identity identifies the connected sum with source
derivatives of ``log Z(J) - log Z(0)``, coefficient by coefficient in the formal
perturbation series. The default causal Itô MSR ``System`` has ``Z(0)=1``:
vacuum contractions require a forbidden response cycle. With physical field
insertions, its connected target therefore supplies formal joint cumulants.
External response insertions supply formal MSR source correlators.

The raw ``Action`` API permits broader vertices. Its legacy moment target does
not divide by a nontrivial vacuum partition function. To compare a connected
target with independent moment-partition cumulants in such a theory, first
normalize the moments by ``Z(0)`` and perform coefficient convolutions at the
same total vertex order.
Finite input cumulants and a formal expansion establish neither a realizable
probability law nor convergence of the series. An absorbed-response callable
must implement its declared R-contracted kernel.

Selecting a weak-noise order
----------------------------

A ``DiagramTerm.noise_power`` gives the power of :math:`\epsilon` under
the following scaling of the supplied MSR action. A covariance line
carries one power. A vertex with :math:`q` response legs carries
:math:`q-1` powers. For example, a third input cumulant has power two,
and a fourth input cumulant has power three. A response line carries
zero powers, including when it is absorbed into a cumulant kernel.

This grading treats the complete Gaussian covariance, including any
initial Gaussian covariance, as proportional to :math:`\epsilon`.
Coefficients of one-response vertices in the lowered Itô action have
power zero. For a coupling shared by the noise and the lowered drift,
the grade therefore refers to this action convention.

Use an inclusive cap on a connected expansion::

    tree_variance = system.expand(
        ("phi_a(t)", "phi_a(s)"),
        orders=[0, 1],
        target="connected",
        max_noise_power=1,
    )

For scalar Gaussian noise and a cubic drift vertex, this keeps the bare
variance and removes the first loop correction, which has noise power
two. With only physical source insertions and at least one response leg
per action vertex, a connected graph with :math:`n` source insertions
and :math:`L` loops has power :math:`n-1+L`. The example uses
:math:`n=2` to select the tree contribution.

The cap is applied to the completed expansion, including when loaded
from cache. Its diagram records, symbolic expression and numerical
evaluation use the same selected terms. A count certificate describes
the full expansion before selection.

Structural zeros in scans
-------------------------

A free Gaussian fourth connected source correlator is exactly zero. Connected
``evaluate`` includes zero selected orders in ``Result.by_order`` while
``Result.per_diagram`` stays empty for those orders. Connected scans preserve
each grid/order zero as a row with ``value=error=0`` and null ``diagram_idx``,
``vertex_type`` and ``n_cross_C``. These rows are coordinate/order placeholders,
not diagrams. ``totals`` and CSV exports retain the zeros;
``by_vertex_type_totals`` does not assign them a vertex family. Plot with
``hue="order"`` to show zero order coefficients. Moment scans retain their
existing row behavior.

Scalar numerical coupling repair
--------------------------------

This implementation also repairs a preexisting scalar numerical-generator
failure: scalar vertex symbols used ``(None, ...)`` as component indices,
although scalar ``VertexInstance`` symbols have no component indices. Numeric
generation now omits those ``None`` entries. This changes a failing scalar
evaluation into the supported scalar value for both targets; it is separate
from connected filtering. Native two- and three-component ordered terms were
checked against the frozen preimplementation source on bounded probes.


Two-point self-energy targets
-----------------------------

For a pair of fields, ``target="self_energy"`` selects diagrams in which two
external response propagators attach to a connected interaction graph.
Cutting one internal propagator must leave the two attachments connected.
Use a physical and a response field for the rate kernel, or two physical
fields for the noise kernel. The two external positions may have any
distinct names.

Use ``target="skeleton"`` when dressing the internal propagators. This
also removes a connected subdiagram carrying neither external attachment
when it joins the rest through exactly two internal lines. A one-line
branch that corrects the mean survives. Each non-local vertex owns all of
its legs, including legs at different times.

``Expansion.diagrams(order)`` returns the selected terms with their external
propagators and ordinary Wick weights. Both targets give zero at order zero.

Call ``Expansion.amputated_terms(order)`` to remove the two external
response lines. Each term supplies its open vertex legs, surviving
propagators, internal time variables and component sums. In the response
channel the response-field vertex leg comes first, even when the input
observable starts with the response field. Multiply the source coupling
weight by ``dyson_factor`` for the convention
:math:`R=(K+\Sigma_R)^{-1}`, :math:`C=R(D+\Sigma_C)R^T`.

Use distinct component labels to recover the full matrix from an isotropic
response. For a vertex with an external response already folded into the
coupling, supply its bare kernel when building the expansion. Each end
records its time anchor and lag. Two ends sharing an anchor and lag give a
local delta. Different lags on one anchor give a shifted delta.


Tabulating a Dyson kernel
-------------------------

For a single-site system, use the physical and response names defined in
its field specification. For example, with fields named ``x`` and ``psi``::

    rate = system.expand(["x_i(t)", "psi_j(s)"], [1, 2, 3], target="skeleton")
    product = rate.self_energy(times, order=3, response=R, covariance=C, n_gauss=8)
    sigma_R = product.sigma_R
    rate_delta = product.local_rate

Use two physical observables for the noise channel. Omit ``response`` and
``covariance`` to use the system’s native free propagators at position zero,
or pass a compatible precomputed ``propagators`` object. ``target="self_energy"``
evaluates the bare-order expansion. A multi-order expansion requires an
explicit ``order``. Each call returns one ``SelfEnergyGrid`` with the contract
identifier ``sft-wick/self-energy-grid/v1`` and its ``grid``, ``order``,
``target`` and ``channel`` (``"R"`` or ``"C"``).

``sigma_R`` and ``sigma_C`` have axes ``(t, s)`` for a scalar and
``(t, s, i, j)`` for a matrix. Index ``i`` belongs to the first time.
``local_rate`` and ``local_noise`` have axes ``(t,)`` or ``(t, i, j)``
and multiply :math:`\delta(t-s)`. The inactive channel contains zero
arrays. The rate enters :math:`R=(K+\Sigma_R)^{-1}` and the noise enters
:math:`C=R(D+\Sigma_C)R^T`. A consumer supplies time-step weights when
integrating a regular kernel. The returned coefficients include the ordered
couplings, diagram multiplicities, MSR phases and Dyson sign.

Supply dressed propagators as full arrays on the strictly increasing
evaluation grid, starting at ``system.t_min``, or as vectorized callables
``f(t, s)``. A callable receives two one-dimensional arrays and returns a
batch of scalars or a batch of matrices with trailing axes ``(i, j)``.
A constant scalar or matrix of the corresponding dimension is also valid.
The covariance must obey :math:`C(t,s)=C(s,t)^T`. Retarded lines use the
identity at the causal-side limit :math:`t=s^+` and vanish for :math:`t<s`.
A response loop tied to one physical clock remains zero by the Itô rule.
Choose unrestricted component routing when dressed propagators break a
diagonal or isotropic reduction of the original expansion. The reduction
check measures deviations against the largest entry at each time pair.

The default ``backend="ordered"`` splits Gauss–Legendre quadrature at both
external times, internal ordering boundaries, and any tabulation knots.
``n_gauss`` gives the number of nodes per integrated clock on a panel.
Panel geometry uses elapsed times. Propagator and coupling callbacks
receive the absolute clock, and evaluation raises if different nodes
cannot be distinguished at its floating-point precision.
Tabulated propagators use bilinear interpolation on separate time panels
and triangular linear interpolation on a shared panel. A causal response
keeps its one-sided diagonal value during interpolation. For static scalar
vertices and tabulated inputs, opt in to ``backend="scalar_grid"`` to group
equivalent scalar products and perform panel contractions using matrix
operations. The two GL backends can differ in floating-point rounding.
``backend="scalar_trapezoid"`` implements the historical scalar nodal-product
Volterra trapezoid for supported first- and second-order graphs. It requires
tabulated lines and static scalar couplings. It refuses higher orders and
unsupported graphs.

For a scalar cubic drift contribution of the form ``-g * x**3``, the
fourth-order skeleton can be tabulated as a pair of products:

.. code-block:: python

   from sft_wick.ext.self_energy import ScalarQuarticFourthOrder

   fourth_order = ScalarQuarticFourthOrder(times, n_gauss=10)
   sigma_r, sigma_c = fourth_order(response, covariance, coupling=g)

Here ``times`` is a uniform mesh from the beginning of the history, and
the propagators are full scalar arrays on that mesh. ``g`` is the real
drift coupling. The two signed grid products contain the fourth-order
response and noise kernels, with zero local coefficients. Reuse the plan
to evaluate each new pair of dressed propagators.

The rule applies Gauss–Legendre quadrature separately to each ordering
of the two internal clocks and the fixed endpoints. Internal knots of
the tabulated propagators lie inside those integration regions. Vary
``n_gauss`` to check their quadrature error. Setting ``max_panels`` uses a
coarser set of fixed endpoints and interpolates the output kernels. This
is an option for an offline full-grid solve. Refine that mesh separately
from ``n_gauss`` and the input propagator grid.


This evaluator uses a finite time history ending at the last requested time
and evaluates spatial arguments at a single site. Raw unequal-time vertices
retain the time of each individual leg. Fixed delays are supported when
amputation pins all independent clocks. A pin on a delayed leg fixes its
root at the requested time plus the delay. The contribution vanishes if
any reconstructed clock lies outside the finite history. Fixed-delay terms
with independently integrated clocks require a shifted quadrature domain
and raise an error here. A shifted delta on a single anchor also raises an
error because this product can store only an ordinary two-time kernel or
a delta at equal times.

With an existing sequence of amputated terms, use
``sft_wick.ext.self_energy.evaluate_self_energy``. Supply the order,
target, channel, component count, dressed lines and ``coupling_values``
in the MSR action convention. For multiple components, also supply the
four boolean routing flags
``line_diagonals=(diag_R, diag_C, iso_R, iso_C)`` used to generate the
terms. Raw unrestricted routing uses ``(False, False, False, False)``.
The workflow method supplies these flags and converts its physical
couplings automatically.
