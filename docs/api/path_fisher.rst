Path Fisher information
=======================

For a fully observed diffusion with known constant covariance rate
:math:`Q`, the continuous path has drift information
:math:`I_{ij}=\int E[(\partial_i b)^T Q^{-1}(\partial_j b)]\,dt`.
The drift derivatives hold the state fixed. Damping and quadratic drift need
raw moments of degrees two, three and four, including products at different
sites. The function returns their contributions by interaction order and sum.

.. code-block:: python

   import numpy as np
   import sft_wick as sw

   S = np.array([[0.50, 0.20], [0.20, 0.35]])
   noise = sw.GaussianNoise(
       sw.SeparableTranslation(sw.ExponentialTemporal(0.0, 1.0), sw.GaussianSpatial(1.0)),
       sw.SpatialImpulse(lambda x, y: (1.0 if x == y else 0.3) * S),
   )
   drift = np.zeros((2, 2, 2))
   drift[0, 1, 1] = 1.0
   system = sw.System(sw.FieldSpec("phi", 2), sw.DiagonalA([1.0, 1.0]), noise,
                      vertices=[sw.LocalVertex("F", drift)])
   parameters = {"gamma_x": ("gamma", 0), "gamma_y": ("gamma", 1),
                 "beta": ("F", 0, 1, 1), "delta": ("F", 0, 0, 1)}
   result = sw.path_fisher(system, parameters, sites=[0, 1, 2], t_final=2)
   print(result.matrix)        # axes follow parameter insertion order
   print(result.by_order[2])   # second-order contribution alone

The example observes each component at each of three sites. If supplied,
``observed`` must list every ``(site index, component index)`` exactly once.
The joint diffusion must be symmetric and numerically positive definite in
component-standardized units. Reusing ``ConstantImpulse`` across several sites
drives them with identical increments, which produces a singular diffusion.
Use ``SpatialImpulse`` to specify each site's covariance with every other site.
A general time-dependent impulse, hidden state, active smooth noise, or a
nonzero or parameter-dependent initial state would require a different score.
Both ``initial_state=None`` and an explicitly all-zero initial state specify this law.
The observation epochs are subtracted before the elapsed time is converted
to floating working units. Integral epochs and drift coefficients therefore
retain unit differences above :math:`2^{53}`. For diffusion inputs whose
entries lose precision on conversion to float64, the moment contractions
and inverse covariance use exact ratios after the numerical definiteness check.
Both path integrators retain the exact binary ratios of the supplied static
damping rates and elapsed time, including mixed integer and floating inputs.
An isotropic ``DiagonalA`` may specify the common rate as a scalar, a
one-element vector, or repeated identical values. All these spellings
give the same matrix in the requested component-coordinate basis.
The ordinary pointwise propagator evaluates exponentials in float64. Building
a native pointwise response or covariance raises ``ValueError`` when an input
rate changes on conversion to float64.

An F coordinate differentiates one coefficient of one local monomial.
For example, jointly varying two equal off-diagonal tensor entries gives
twice the direction of ``("F", 0, 0, 1)``. Two names for the same monomial
produce identical rows and a parameter null direction.
A finite perturbative sum is an estimate of the information. Interpreting
the exact value as a bound for summaries of the path requires a regular
nonexplosive diffusion with square-integrable scores on the observation interval.
The default computes each interaction order from the finite Itô equations for
equal-time moments. A diffusion term removes two fields and a quadratic vertex
adds one field while consuming one interaction order. Only the dependencies of
the requested moments enter the evolution. Constant diagonal rates give
exponentials times polynomials, including the repeated-rate limit. The solver
propagates their coefficients as exact ratios of its finite inputs, combines
terms in physical score units, and increases decimal precision until each
nonzero exponential sum is enclosed to relative width at most
:math:`10^{-18}` before conversion to float. This controls evaluation of
the finite-order score with the computed diffusion precision. Uncertainty
in the input model, matrix inversion or perturbative truncation is separate.
A long observation can therefore resolve a fast initial transient without
choosing a quadrature grid. A marginal exceeding the solver's 64 MiB
estimated expansion budget, or an exponential sum unresolved at 5,120
decimal digits, raises a diagnostic error.
The result records ``c_source="ito_generator"`` and both node counts are
``None``.

For an independent Wick evaluation, pass ``n_gauss`` (inner moment quadrature)
or ``n_time`` (outer time integral). If one is omitted its grid uses 12 inner
or 16 outer nodes. Refine both counts separately, particularly when the
observation spans many damping times. The result records both node counts
and the source of the closed-form covariance. Free moments pair the exact
equal-time OU covariance at the requested time nodes. At interacting orders,
each inner node inserts a drift vertex. Between consecutive vertices the
conditional OU transition pairs the Gaussian increments and propagates the
remaining fields. On each interval of length :math:`h`, a term has the
form :math:`h^d \exp(rh)`. Applying the finite inner rule to two such
functions gives another sum of these terms. Each Fisher entry combines
all site and component contributions in exact binary-input units before
the outer quadrature is evaluated. Positive outer sums use directed decimal
bounds with increasing precision until the relative width of the signed
result is at most :math:`10^{-18}`. Refining the grid tests the separate
time-discretization error.

The implementation skips unreachable interaction orders. It limits the
reachable time simplex to eight million quadrature points and the estimated
inner expansion storage to 64 MiB per marginal. Rules with 512 or more
nodes use a banded solver. A separate 64 MiB estimate for up to twelve
free-moment terms per node limits the rule size to 10,922 nodes.
Exceeding a limit raises a diagnostic error.

Each site and component has its own field unit. A score moment depends only on
drift terms upstream of its fields through the requested interaction order.
Both methods combine vertices contributing to the same monomial as exact
binary ratios, then contract the moment with the full observed diffusion precision.

At finite precision, both methods have a range limit for simultaneous active
drift couplings. Let :math:`d` be the largest minus the smallest binary exponent
of their nonzero coefficients in the working field units of one
moment, and :math:`k` the highest requested order allowed by its Gaussian
parity. The calculation raises ``ValueError`` if :math:`(d+1)k>1022`.
This conservative check keeps products of
normalized couplings within the normal range of float64. It concerns only the
active terms for that moment. The supplied Wick grid or the perturbative order
can still limit accuracy within that range.

.. automodule:: sft_wick.inference
   :members: path_fisher, SpatialImpulse, PathFisherResult
