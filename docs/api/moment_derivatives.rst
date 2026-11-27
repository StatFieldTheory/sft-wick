Derivatives of finite-order moments
===================================

Use :meth:`~sft_wick.System.sensitivity` for a directional derivative of a
moment at the current system. Use :class:`~sft_wick.MomentPolynomial` to
evaluate a finite-order moment at many values of its bare coupling or
covariance amplitudes. Both interfaces use the component and point conventions
of :meth:`~sft_wick.Expansion.evaluate`. An integer order selects one
coefficient. Pass a sequence such as ``(0, 1, 2)`` to sum those coefficients.

The built-in pointwise response and covariance require static damping rates
that can be represented exactly in float64. When distinct damping rates
give nearly identical responses, the derivative and polynomial evaluators
can retain the native OU exponentials at higher precision on the requested
quadrature nodes. Direct white and exponential OU covariance contractions
also retain the difference between nearby modes. Tabulated covariances and
user callbacks retain the precision of the values they supply.

For example, a scalar damped field driven by additive white noise has a
moment at two distinct times:

.. code-block:: python

   import numpy as np
   import sft_wick as sw

   system = sw.System(
       sw.FieldSpec("phi", 1), sw.DiagonalA([0.8]),
       sw.GaussianNoise(
           sw.SeparableTranslation(sw.ExponentialTemporal(0.0, 1.0),
                                   sw.GaussianSpatial(1.0)),
           sw.ConstantImpulse([[0.5]])),
       vertices=[sw.LocalVertex("F", np.array([[[0.2]]]))],
   )
   props = system.propagators(t_max=1.5, c_closed_form_only=True,
                              diag_C=False, progress=False)
   obs = ("phi(x)", "phi(y)")
   measurement = dict(positions={"x": 0., "y": 0.6}, t_final=1.5,
                      external_times={"x": 0.9, "y": 1.5},
                      component_pair=(0, 0), n_gauss=12)
   result = system.sensitivity(
       obs, {"damping": ("gamma", 0), "coupling": ("F", 0, 0, 0)},
       orders=[0, 1, 2], propagators=props, **measurement)
   poly = sw.MomentPolynomial.from_system(
       system, obs, [0, 1, 2], props, parameters={"coupling": ("F", 0, 0, 0)},
       **measurement)
   np.testing.assert_allclose(poly.grad()[0], result.gradient["coupling"])
   value = poly({"coupling": -0.1})
   curvature = poly.hessian(order=2)

Single insertions
-----------------

Each term contains one marked vertex. A variation of the free action adds one
vertex to the expansion. Differentiating an interaction replaces one of its
occurrences. In both cases ``result.by_order[n]`` gives the derivative of the
original order-`n` moment. ``result.gradient`` sums the requested orders.
With ``gl_error=True``, ``gl_error="enhanced"`` or ``n_gauss="auto"``,
``result.quadrature[name]`` gives one record per insertion. Each record's
``diagrams`` includes the original order, value, error estimate and error
kind. Automatic quadrature also records the grids used for the comparison.
These diagnostics apply to each marked integral. The errors in two
insertions evaluated on the same grid can be correlated.
For randomized QMC with ``qmc_replicas``, each insertion record includes its
actual seed, total sample budget, replica count and heavy-tail setting.
Each diagram stores its ``replica_values``, error and ``error_kind``, plus
the evaluator's ``qmc_diagnostics`` when available. A ``heavy_tail`` row
retains the point estimate and reports NaN for its standard error.
With ``seed=None`` each insertion can draw a different seed. The per-insertion
seed reproduces its samples. Insertions using the same seed can have correlated
errors, so their standard errors cannot in general be combined in quadrature.
A replacement may name an initial cumulant such as ``I3`` and supply its
propagated differential with ``already_R_contracted=True``.
All directions and all insertions in a composite direction use the same
external time integrals, including when ``integrate_over`` is an iterator.
At original order zero, repeated external labels denote one physical point
and one time, including when that time is integrated. Distinct labels
allow independently integrated times at the same spatial position.

* ``("gamma", a)`` differentiates diagonal damping at fixed bare noise and
  interactions. The insertion represents the drift perturbation
  :math:`-e_a\phi_a`. For a cumulant convolved with the retarded response,
  this also differentiates its propagating response legs.
* ``("F", a, b, c)`` changes one ordered entry of a static vertex named
  ``F``. The tuple starts with the actual vertex name. If two entries share
  a physical parameter, sum their absolute-coordinate derivatives or supply
  one replacement tensor with the desired direction in both entries.
* ``("S", a, b)`` changes the independent white covariance coordinate of a
  ``ConstantImpulse``, including its transpose when the indices differ.
  ``("lambda",)`` and ``("sigma_t",)`` change the amplitude and correlation
  time of the built-in ``SeparableTranslation`` / ``ExponentialTemporal``
  covariance, with temporal factor :math:`\lambda e^{-|t|/\sigma_t}`.
  The amplitude is its zero-lag value. For a custom kernel or impulse,
  supply the derivative of its actual covariance as an explicit insertion.
* For model-specific parameters, supply ``Insertion(vertex)`` for a free
  action variation, or ``Insertion(vertex, replaces="K3")`` for a change to
  that interaction. One named direction may contain a tuple of insertions.
  Supply bare physical derivatives in the vertex's usual units. The engine
  supplies the MSR factors and counts all possible marked occurrences.

The coordinate names ``gamma``, ``S``, ``lambda`` and ``sigma_t`` refer to
the built-in directions. For an interaction with one of these names, specify
its derivative explicitly with ``Insertion(vertex, replaces=name)``.

A derivative of an already response-convolved covariance can be supplied
as a two-leg ``NonLocalVertex`` with ``already_R_contracted=True``. For a
pulse-width parameter that changes both this covariance and a third
cumulant, also supply the three-leg replacement at fixed response.
Callable derivative kernels have the same batching, coordinate ordering,
and time-kink declarations as ordinary vertex kernels.

Accuracy and cost
-----------------

The node count of a fixed Gauss-Legendre rule is not checked against the
integrand. A correlation time much shorter than the observation window needs
more nodes than the default. On the mixed-noise model of demo 5, observed
from 0.5 to 2.1 with 12 nodes, the ``("lambda",)`` derivative of an order-0
variance has relative error ``1.6e-7`` at ``sigma_t = 0.05`` and ``6e-2`` at
``sigma_t = 0.01``.
With 48 nodes the error at ``sigma_t = 0.01`` is ``2e-13``. ``gl_error=True``
reports an estimate of this error.

``n_gauss="auto"`` refines to the relative ``gl_tol``. Its values are not
accurate to the last digits. Compare a derivative with a reference at a
fixed node count.

For constant diagonal damping with the built-in closed-form covariance, the
response and covariance modes are evaluated with extended precision in two
cases. The first is two rates closer than ``2.2e-4`` relative, or whose
difference times the shortest interval between the observation clocks is
below ``2.2e-4``.
The second is a sum over components that cancels at a quadrature node, which
three or more clustered rates can produce with couplings of alternating sign.
The binary64 evaluation of a derivative tests each node for 12 cancelled
binary digits. When a node fails, or the binary64 product leaves its range,
the nodes evaluated with it are summed exactly and those that lost 8 binary
digits are read again. A polynomial coefficient detects 8 cancelled binary
digits in its sum over component assignments, unless the summands pair off
with opposite signs. The first case applies to every diagram and has cost
about 100 times the binary64 evaluation in the measured examples. In the
second case the batch of nodes is summed once in exact arithmetic and only
the affected nodes or coefficients are read again. Derivatives whose weights
cancel across rates between 5 percent and a factor of two apart took 2.6 to
10 times the binary64 evaluation in the measured examples. Of 759 random
models with rates between 0.03 and 30 and no imposed cancellation, 11 took
1.5 to 2.9 times as long as without this check.

Two cancellations are not detected. A polynomial with one coordinate per
tensor entry stores each coefficient in binary64, so a point where the
entries cancel keeps the roundoff of the largest monomial: for a signed
binomial combination of 3, 4 and 5 rates spaced ``2.2e-4`` apart the relative
errors are ``5e-10``, ``8e-5`` and of order one. A whole-vertex coordinate or
``System.sensitivity`` along that combination keeps full accuracy. A
derivative whose quadrature nodes cancel each other, with no cancellation at
any single node, has the relative error of that cancellation times ``1e-16``.
The same holds when every node loses fewer than 12 binary digits, and for a
node that loses fewer than 8 in a batch that is summed exactly: a binary64
mode has relative error of about ``1e-16`` times its rate times its lag, so
at rate times lag of several hundred such a derivative is accurate to about
``1e-10``.

Extended precision reads a decaying mode down to ``exp(-250000)``. A growing
mode in the system, coupled or not, extends the range that must be kept, and
a stiff mode can then fall outside it. The cancelling sum keeps its binary64
samples and a ``RuntimeWarning`` is issued: with clustered rates near 1, a
coupled rate of ``4e5`` and an uncoupled rate of ``-4e4`` the relative error
of a third difference was ``2e-9``.

A result above the largest binary64 number raises ``ValueError`` with
``gauss_legendre``, ``exact``, ``nquad`` and ``qmc_vectorized``. The scalar
``qmc`` method raises it when an exact sample leaves the range and otherwise
can return a non-finite estimate. A used growing mode whose binary64 response
sample is infinite raises the same error even when the result is
representable. An ``OverflowError`` raised by Python code inside a coupling
or covariance callable is passed on unchanged.

Static damping rates must be exactly representable in binary64, so
``Fraction(1, 3)`` and ``Decimal("0.1")`` are refused. A scalar of another
numeric library is read through ``float`` and must compare equal to that
float. SymPy rationals do not compare equal to floats: pass ``float(rate)``.

Polynomial coordinates
----------------------

In ``from_system``, a whole-vertex multiplier such as ``{"strength": "F"}``
has reference value one. A tensor coordinate such as ``("F", 0, 0, 0)`` is
the absolute bare entry and can start at zero. Fixed-shape callable vertices
can have whole-vertex multipliers. Explicitly split a kernel into named
fixed spatial and temporal shapes to vary their amplitudes independently.
Changing those shapes requires constructing new coefficients.

To vary the Gaussian covariance with fixed response, pass
``covariance_channels={"name": (reference_value, unit_C), ...}`` in place
of ``propagators``. Their sum defines the full covariance. Each
``unit_C(x, t, y, s)`` returns its component matrix. A polynomial obtained
from ``MomentPolynomial.from_result(expansion, result, parameters=...)``
supports whole-vertex multipliers in the evaluated rows.
Each covariance line contributes its own linear combination of unit kernels.
Coefficients are collected by multiplying these linear forms on the Wick
diagram. Changing a channel's units therefore rescales its monomial
coefficients and its reference amplitude reciprocally. The default exploits
diagonal response only when the model declares that structure. A general
matrix response keeps cross-component propagation.
The stored coefficients use binary64. If channel units or individual coupling
entries span extreme scales, the constructor can combine the selected entries,
kernel values and quadrature weights in small blocks with exact binary arithmetic.
A nonzero final coefficient outside the representable range raises
``ValueError``. Polynomial values and derivatives likewise handle
intermediate powers that overflow at otherwise valid parameter values.

For static local interactions, you can vary all ordered entries of a tensor
in one call. The integrator sums over blocks of component assignments on
each Wick diagram. Coordinates that enter the drift through a symmetric sum
retain their distinct names and have equal derivatives. The same call can
include linear covariance channels.
At zero initial mean a mixture of local tensor entries and whole-vertex
multipliers uses the original diagrams. Static tensor factors are contracted
in component blocks. Callable factors are evaluated at their vertex times.
With a translated initial mean, an absolute tensor coordinate may introduce
additional vertex labels during construction.

Information from a vector of moments
------------------------------------

For a fixed observation law, form the Jacobian of the observed means and the
covariance of those same observations. Whitening the Jacobian gives
:math:`J^T\Sigma^{-1}J`, the information in the linear projection of the
score on the centered statistics, when their covariance is nonsingular.
An invertible transformation of the data preserves exact likelihood information
but may change this linear projection. For example, the real cube of each
measured field value determines that value exactly.

A Gaussian working likelihood with a prescribed mean and a fixed positive
covariance also has Fisher matrix :math:`J^T\Sigma^{-1}J`. When constructing
a perturbative physical forecast, use the same truncation of each observed
random variable for its mean derivative and its covariance. For a physical
parameter that changes several driving cumulants, include every such change
in the derivative.

The frozen object records the coordinate order in ``parameters``, the
construction point in ``reference``, and monomial coefficients separately
for each diagram order in ``coefficients``. Gradients and Hessians follow
the same coordinate order and can be evaluated at zero or at signed values.

.. autoclass:: sft_wick.Insertion

.. autoclass:: sft_wick.SensitivityResult

.. autoclass:: sft_wick.MomentPolynomial
   :members: from_system, from_result, evaluate, grad, hessian
