Moment emulation and estimator covariance
=========================================

Moment emulation
----------------

``sft_wick.emulator.MomentPolynomialEmulator`` fits the shape-dependent
coefficients of native moment polynomials. Use ``training_grid`` to
construct a tensor of Chebyshev nodes. Evaluate one ``MomentPolynomial``
at each node, and reserve separate points for calibration.

.. code-block:: python

   from sft_wick.emulator import MomentPolynomialEmulator

   box = {"elapsed": (0.5, 2.0), "separation": (0.0, 1.0)}
   nodes = MomentPolynomialEmulator.training_grid(box, (6, 8))
   emulator = MomentPolynomialEmulator.fit(
       box, (6, 8), training=map(build_polynomial, nodes),
       calibration_points=calibration_points,
       calibration=map(build_polynomial, calibration_points),
   )
   estimate = emulator.estimate([1.2, 0.4], amplitudes)
   prediction = emulator.evaluate_or_exact(
       [1.2, 0.4], amplitudes, exact=evaluate_directly, rtol=1e-4,
   )

Every row must describe the same perturbation orders and amplitude
coordinates. The set of possible amplitude powers must be fixed across
the shape box. The empirical coefficient bounds describe a new shape
drawn from the calibration design. They include the sum of absolute
amplitude-weighted coefficient errors. ``polynomial_at`` returns the
interpolated native polynomial with its per-term coefficient bounds.
``evaluate_or_exact`` accepts a direct evaluator receiving the shape,
amplitude coordinates and order. It calls the direct evaluator if the
interpolant cannot be represented or its error bound exceeds the tolerance.
Both paths enforce the shape box.
Use ``evaluate_jax`` with the optional JAX dependency and binary64 enabled
inside a likelihood with a bounded prior. The JAX path refuses subnormal
shape coordinates. An unresolved nonzero amplitude product or compensated
sum yields a NaN value and an infinite error bound.

The emulator's upper error bound can certify a pass at a specified
tolerance. If the bound is larger than the tolerance, it leaves the actual
error unresolved. To verify specific failure points, compare the candidate
against a separate, independently calibrated reference with an absolute
error radius. The candidate's distance from the reference center, minus
that radius and clipped at zero, is a lower bound on the actual error.
Adding the radius gives an upper bound. For relative error, divide the
lower bound by the largest possible reference magnitude and the upper bound
by the smallest, provided the reference interval excludes zero. This
separates definite failures, definite passes and unresolved points within
the reference's calibration scope. Reserve the held-out truth for checking
the classifications.

Sampling covariance and Fisher information
------------------------------------------

``Expansion.covariance`` evaluates the covariance of two weighted,
possibly lagged field products. Each sample gives the positions in
component order. The time window defines a normalized uniform average
or a point mass when its endpoints coincide. An optional ``time_weight``
multiplies that measure at the window time ``t``, and leg ``i`` is at
``t + lags[i]``. To weight each external leg over its own time, see
:ref:`external-functionals`.

.. code-block:: python

   from sft_wick.uq import MomentEstimator, MomentSample, fisher

   power = MomentEstimator(
       components=(0, 1), window=(0.5, 1.8),
       samples=(MomentSample((0.0, 0.7)),),
   )
   variance = expansion.covariance(power, power, propagators, n_time=12)
   information = fisher(mean_jacobian, sampling_covariance,
                        covariance_jacobian=covariance_jacobian)

The implementation sums connected cumulant partitions that cross the
two estimators. It groups each partition by total perturbation order and
uses the expansion's largest order by default. Set ``order`` to choose
another truncation. The window quadrature splits wherever opposite
estimator legs coincide after applying lags. For other discontinuities
in the time weighting, split the window into separate estimates and
combine their covariances using the window weights.

``fisher`` takes the derivatives of the predicted statistics and, when
requested, of the total covariance. It returns the mean and covariance
information terms separately. A fixed theory covariance can be included
in the likelihood matrix. A rank-deficient result leaves
``parameter_covariance`` unset.
