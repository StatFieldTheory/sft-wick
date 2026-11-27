Certified moment intervals
==========================

Install the optional dependency with ``pip install 'sft-wick[arb]'``.
For a finite-start OU system with static diagonal response, additive noise
and local drift vertices, build direct propagators and evaluate one point:

.. code-block:: python

   from sft_wick.ext import certified

   props = system.propagators(t_max=2.0, c_closed_form_only=True)
   result = certified.evaluate(expansion, props, positions={"x": 0, "y": 0.5},
                               t_final=1.0, orders=[2])
   print(result.total.lo, result.total.hi)
   print(result.per_diagram[0]["certified"])

The exact route lifts the represented model inputs into rational arithmetic.
On each causal time region, repeated exponential rates give confluent divided
differences. Arb encloses the exponentials, the spatial factors, and all
subsequent arithmetic. The colored covariance uses the built-in exponential
temporal kernel with a Gaussian or exponential spatial factor. An additive
constant white covariance may be supplied separately. Certification applies
to this finite-order coefficient. Higher perturbative orders and parameter
uncertainty are outside its scope.

Pass ``n_gauss=8`` to evaluate the same regions by Gauss–Legendre quadrature.
The evaluator splits at external times and covariance kinks. Each slice of
the resulting analytic integrand has a Bernstein ellipse bound. Positivity
of the quadrature weights gives the tensor-product bound by summing the
coordinate errors. The enclosure also includes the rounding of nodes,
weights and the final sum. Tensor cost grows with the number of internal
times. These routines are intended for individual reference points.

Reading an interval
-------------------

``tight_lo`` and ``tight_hi`` are binary64 endpoints rounded outward from the
computed ball. They include the truncation bound on the GL route. The
default ``lo`` and ``hi`` additionally allow a reporting radius of
:math:`2^{-44}\sup |I|`, where :math:`I` is the computed ball. This fixed
resolution lets a user compare a rounded backend value with the reported
interval. It does not bound the errors of that backend. Set
``report_bits=None`` to use the tight endpoints for both pairs. Increase
``precision`` above the default 192 bits to resolve cancellation in the
analytic expression. Each total is summed before conversion to endpoints.

``evaluate_ir`` accepts a WickIR record with its evaluation coordinates,
a direct propagator cache wrapped in ``Propagators``, and the tensors in
the record's MSR convention. The filtered-Poisson function evaluates the
continuous Campbell cumulant of its specified pulse and response directly.
It includes events before the field initial time and handles coincident
pulse and response rates. Arbitrary model callbacks require their own
certified representation.

.. automodule:: sft_wick.ext.certified
   :members:
