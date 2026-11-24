Computing Perturbative Expansions
=================================

The function :func:`~sft_wick.perturbation.compute_moment` is the main
entry point for perturbative calculations.


Basic Usage
-----------

.. code-block:: python

   from sft_wick import Field, Vertex, Action, compute_moment

   phi = Field('phi', 'physical', n_components=3)
   psi = Field('psi', 'response', n_components=3)

   v = Vertex(fields=[phi, phi, psi], coupling='F')
   action = Action(vertices=[v])

   obs = [psi('a', 'w'), phi('b', 'x'), phi('c', 'y'), phi('d', 'z')]
   result = compute_moment(obs, action, order=2)

This computes:

.. math::

   \langle \mathcal{O} \rangle_S
   = \sum_{n=0}^{2} \frac{(-1)^n}{n!}\,
     \langle \mathcal{O}\, S_{\mathrm{int}}^{\,n} \rangle_{S_0}


This is the raw moment series. For a normalized causal Itô MSR action the
vacuum partition function is one. For generic actions the moment target
supplies the numerator of the normalized moment. See :doc:`connected_targets`
for connected source insertions and the assumptions for cumulants.

The engine drops :math:`R(x,x)` and directed response cycles, following the
Itô convention. Convert Stratonovich dynamics to Itô form first, for example
with ``MultiplicativeImpulse(interpretation='stratonovich')``. Using
:math:`\Theta(0)=1/2` alone would introduce a spurious
:math:`-k C(T,T)T/2` for a linear vertex without the Jacobian counterterm.


The ``PerturbativeResult`` Object
----------------------------------

:func:`~sft_wick.perturbation.compute_moment` returns a
:class:`~sft_wick.perturbation.PerturbativeResult` with three main
attributes:

``order_terms``
   A ``dict[int, Expr]`` mapping perturbative order to the simplified
   expression at that order.

``total``
   A single :class:`~sft_wick.expressions.Expr` summing all non-zero
   order contributions.

``diagrams_by_order``
   A ``dict[int, list[DiagramInfo]]`` storing the Feynman diagram
   records for each order.


Accessing Individual Orders
---------------------------

.. code-block:: python

   # Single order
   expr_0 = result.order(0)
   expr_1 = result.order(1)

   # LaTeX output
   print(expr_0.to_latex())
   print(expr_1.to_latex())

   # Full result (all orders)
   print(result.to_latex())


Multiplicity routing
--------------------

Pass ``routing="multiplicity"`` to ``System.expand``,
``compute_moment`` or ``compute_moment_numerical``, or set
``expand.routing: multiplicity`` in the workflow YAML. At positive orders
this uses one representative per typed spatial topology class. Each
representative is weighted by its number of labelled topologies and the
number of operator pairings of each labelled topology.

The generator builds response edges first and fills the remaining physical
legs with covariance edges. At each step it retains a partial graph only
when its ordered edges form the canonical prefix under the allowed point
relabellings. For a completed graph the labelled multiplicity is the order
of the vertex relabelling group divided by the order of the subgroup that
fixes the graph. Parallel-edge permutations and covariance-loop flips enter
the separate count of leg routings. External points remain distinguished.

The coupling at a local vertex is averaged over separate permutations of
its physical and response legs, including for a time-dependent coupling.
A non-local vertex keeps its leg order by default. Its ``leg_symmetry``
may declare an already symmetric coupling (``declared``) or request an
explicit average over joint permutations of each leg's indices and
coordinates (``symmetrize``). The typed layout keeps the positions of
ordered non-local legs distinct. The explicit average accepts up to
5,040 permutations per vertex and requires equal component dimensions
within each permuted role.

The default ``routing="enumerate"`` remains available as a reference.
The two routes describe the same integrals, but finite sampled estimates
can differ under relabelling of integration variables. Certified
multiplicity expansions check weighted pairings and point orbit sizes
against the independent counts. Small value checks use synthetic inputs
invariant under relabelling points of the same vertex type.


Reading one order on demand
---------------------------

With a workflow ``System``, use
:meth:`~sft_wick.workflow.system.System.iter_diagrams` for a single pass over
one order. The default route is ``"multiplicity"``. Each item is the same
reduced ``DiagramTerm`` at the same position as in
``system.expand(observable, orders=order, routing="multiplicity").diagrams(order)``.

.. code-block:: python

   from contextlib import closing

   observable = ("phi_a(x)", "phi_b(y)")
   with closing(system.iter_diagrams(observable, order=10)) as terms:
       first = next(terms, None)

:meth:`~sft_wick.workflow.system.System.iter_batches` groups successive
terms into tuples. The final tuple can be shorter than ``batch_size``.
A consumer can release each tuple after processing it.

.. code-block:: python

   for batch in system.iter_batches(observable, order=10, batch_size=256):
       for term in batch:
           process(term)

Both methods accept ``indices``, a finite iterable of nonnegative integers.
They reject ``str``, ``bytes``, ``bytearray``, and ``memoryview`` as index
collections. To use an integer buffer, pass its values as a list.
Positions start at zero within the specified order and routing. For example,
``indices=[100, 2, 2]`` yields positions 2 and 100 in diagram order if both
exist. Repeated positions yield once, and positions past the end are skipped.
On the on-demand route, a sparse selection scans topology representatives
up to the last requested position and constructs only the selected terms.

Starting a new iteration starts the traversal again. For a centered model
without an expansion cache, the default route constructs terms as requested.
Supplying ``cache_path``, requesting ``certify=True``, using
``routing="enumerate"``, or reconstructing a nonzero initial mean uses the
complete expansion before applying the selection or delivering the first
item. Cache entries then
hold the full expansion. A certified read repeats the complete checks even
on a cache hit. Use :meth:`~sft_wick.workflow.system.System.expand` when
the caller needs the certificate, symbolic totals, or the diagram lists.


What Happens Internally
-----------------------

For each order *n* from 0 to the requested maximum:

1. **Multinomial expansion:** ``Action.all_vertex_combinations(n)``
   generates all ways to pick *n* vertices with the associated
   multinomial coefficient.

2. **Vertex instantiation:** each selected vertex is converted into a
   :class:`~sft_wick.vertices.VertexInstance` with fresh internal
   indices via :class:`~sft_wick.indices.IndexContext`.

3. **Wick contraction:** the observable operators and vertex operators
   are concatenated and contracted.  When ``collect_topology=True``
   (the default), the **spatial-level engine**
   :func:`~sft_wick.wick.wick_contract_spatial` is used: it enumerates
   *spatial topologies* (R-edge and C-edge assignments between spatial
   points) rather than individual operator-level pairings.  That avoids
   the combinatorial explosion from component-index routing at higher
   orders.  The component routings of a topology are then enumerated,
   and their number is its count of operator-level pairings.  When
   ``collect_topology=False``, the operator-level engine
   :func:`~sft_wick.wick.wick_contract` is used instead, enumerating
   all non-vanishing pairings explicitly.  That path builds the
   expression and individual ``DiagramInfo`` records. Positive orders have no
   ``DiagramTerm`` objects, so
   :meth:`~sft_wick.workflow.system.System.expand` and the YAML field
   ``expand.collect_topology`` refuse it there.

4. **Expression assembly:** each non-zero contraction (or the routings
   of a spatial topology) is multiplied by the coupling
   symbols, wrapped in spatial integrals and component summations, and
   scaled by the prefactor
   :math:`(-1)^n / n! \times \text{multinomial coeff}`.

5. **Diagram-based grouping** (``collect_topology=True``): terms whose
   Feynman diagrams are isomorphic (under dummy-variable relabeling
   and graph isomorphism) are grouped, factoring out propagators with
   canonical indices and summing coupling coefficients.

6. **Simplification:** the grouped expression is passed through
   :func:`~sft_wick.simplify.simplify` (flatten, absorb rationals,
   eliminate zeros, collect like terms).

7. **Response phase** (``response_phase=True``): each term is
   multiplied by :math:`(-\mathrm{i})^n`.


Sign and Factorial
------------------

The prefactor for order *n* with multinomial coefficient *M* is:

.. math::

   \frac{(-1)^n}{n!} \times M

For a single vertex type (:math:`M = 1`), this is the alternating-sign
factorial series.


Itô Prescription and Causality
-------------------------------

The engine is Itô.  Two rules eliminate vanishing contributions at
contraction time:

**Equal-point R vanishes:**
:math:`R(x,x) = 0`, the Itô discretisation convention
:math:`\Theta(0) = 0`.  This eliminates self-response contractions and
intra-vertex tadpoles in local vertices.

**Causal R-loops vanish:**
Any closed loop of response propagators
:math:`R(a,b)\,R(b,c)\cdots R(z,a) = 0`,
since the retarded propagator :math:`R \propto \Theta(t - t')` would
require a cyclic time ordering :math:`t_a > t_b > \cdots > t_a`, which
is impossible.

Both rules are one function, :func:`~sft_wick.wick.r_vanishes`, which
both Wick engines call: an equal-point R is the shortest closed loop.  The
numerical layer applies :math:`\Theta(0)=0` at every R evaluation, so it
computes the Itô SDE.

For additive noise the Itô and Stratonovich moments coincide.  The
equal-point term of a drift vertex is :math:`\Theta(0)\,\partial_a f_a`,
which the Jacobian of the Stratonovich path integral
:math:`-\tfrac12\int\mathrm{d}s\,\partial f/\partial\varphi` cancels, and
sft-wick emits neither.

With multiplicative noise they differ.  The equal-point term of a vertex with
two or more ψ legs is the drift :math:`\Theta(0)\,\partial_b D_{ab}(\varphi)`,
and the Stratonovich value needs the amplitude :math:`g` of
:math:`D = g g^{\mathsf T}`, which a diagram does not carry.  A Stratonovich
SDE is therefore computed in its Itô form, with the noise-induced drift
:math:`\tfrac12\sum_{jk} g_{jk}\,\partial_j g_{ik}` written into the drift.
At L1 :class:`~sft_wick.workflow.specs.MultiplicativeImpulse` with
``interpretation='stratonovich'`` does that conversion; see :doc:`workflow`.

Do **not** set :math:`\Theta(0)=1/2` without the Jacobian: for the
linear vertex that adds a spurious :math:`-k\,C(T,T)\,T/2`, 200 % /
400 % / 800 % of the exact answer at :math:`T = 4/8/16`.


Response Phase Convention
-------------------------

When ``response_phase=True`` (the default), each term in the result is
multiplied by :math:`(-\mathrm{i})^n` where *n* is the number of
response propagators in that term.  This implements the MSR convention:

.. math::

   \langle \phi(a)\,\psi(b) \rangle = -\mathrm{i}\,R(a,b)

The phase is applied **after** simplification so that like-term
collection is unaffected.  Pass ``response_phase=False`` to get raw
*R* propagators.  The flag changes the symbolic output only: ``order(n)``,
``to_latex`` and the rendered terms.  ``DiagramTerm.evaluate_coupling`` and
the integrators always use the physical phase, so numbers do not depend on it.

The phase can also be applied manually to any expression:

.. code-block:: python

   from sft_wick import apply_response_phase
   phased = apply_response_phase(raw_expr)


Diagram-Based Term Collection
-------------------------------

When ``collect_topology=True`` (the default), the spatial-level
contraction engine first enumerates spatial topologies, which reduces
the number of terms.  These terms are then grouped by Feynman diagram
isomorphism: two diagrams
are considered isomorphic when there exists a relabeling of dummy
integration variables (and, for C propagators, a spatial-argument
swap exploiting :math:`C(x,y) = C(y,x)`) that maps one propagator
set onto the other.

The algorithm computes a **canonical graph form** for each term by
trying all permutations of internal spatial variables.  For *n*
integration variables this costs :math:`O(n!)`, fast for the
practical range :math:`n \le 4`.

Propagators are factored out with canonical component indices, and the
coupling coefficients are summed with indices appropriately permuted.
For example, if two Wick pairings produce:

.. math::

   F_{i_0 i_1 i_2}\,R_{a\,i_2}(x,y_0)\,C_{i_0 i_1}(y_0,y_0)
   + F_{i_0 i_2 i_1}\,R_{a\,i_1}(x,y_0)\,C_{i_0 i_2}(y_0,y_0)

the second term's internal indices are relabelled to match the first,
yielding:

.. math::

   \bigl(F_{i_0 i_1 i_2} + F_{i_0 i_2 i_1}\bigr)\,
   R_{a\,i_2}(x,y_0)\,C_{i_0 i_1}(y_0,y_0)

At second order and above, spatial-variable relabeling (e.g. swapping
:math:`y_0 \leftrightarrow y_1` for two copies of the same vertex)
merges additional equivalent pairings, further reducing the number of
terms.

Pass ``collect_topology=False`` to :func:`~sft_wick.perturbation.compute_moment`
to contract at the operator level, which builds no ``DiagramTerm``.  The result
still goes through :func:`~sft_wick.simplify.collect_by_diagram`, and
:func:`~sft_wick.wick.wick_contract` gives the raw sum over pairings.
:func:`~sft_wick.simplify.collect_by_diagram` can also be called directly:

.. code-block:: python

   from sft_wick import collect_by_diagram
   collected = collect_by_diagram(raw_expr)

   # Backward-compatible alias:
   from sft_wick import collect_by_topology  # same function


Zeroth-Order Calculations
-------------------------

At order 0, no vertices are involved; the result is purely the Wick
contraction of the observable under the free action:

.. code-block:: python

   result = compute_moment(obs, Action(vertices=[]), order=0)
   # Only result.order(0) is non-trivial
