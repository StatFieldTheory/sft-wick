Truncation uncertainty
======================

A perturbative partial sum carries numerical integration error and,
separately, uncertainty from omitted terms. The optional
:mod:`sft_wick.uq` workflow estimates the latter under an explicit
coefficient model.

Provide a consecutive array of computed terms, one row per point and
one column per order, including the free term. An expansion with known
even parity uses ``order_step=2``, so columns are orders 0, 2, 4, and
so on. Supply a positive reference amplitude in the observable's
units and a dimensionless ``q`` per point. For one static local nonlinear
drift and constant diagonal damping, ``drift_scale`` obtains a natural
scale from the response memory and the Gaussian component variances.
An ``explicit_R`` override requires supplying a separate scale computed from
the resulting response.

.. code-block:: python

   from sft_wick.uq import TruncationModel, with_error_budget

   orders = (0, 2, 4)
   terms = [[result.by_order[order] for order in orders]]
   reference = [abs(result.by_order[0])]
   coordinates = [result.t_final]

   model = TruncationModel.fit(
       terms, [0.23], reference, coordinates,
       order_step=2, growth="factorial",
   )
   prediction = model.predict(
       terms, [0.23], reference, coordinates, target_order=10,
   )
   annotated = with_error_budget(result, prediction)
   estimate = annotated.error_budget.truncation
   half_width = estimate.half_width(0.95)

The model represents each reduced coefficient as a Gaussian process
draw with a common variance and a scaled inverse chi-square prior.
Give each coordinate a kernel length in the same units. Optional
``q_multipliers`` represent uncertainty in the dimensionless scale. They
receive equal initial probability and are updated with the computed
coefficient likelihood. The marginal predictive distribution is a
Student-t mixture and ``prediction.covariance`` carries the joint
inference uncertainty across points.

The covariance keeps the dimensional weights and point correlations at
full scale until the final binary64 conversion. A positive marginal
variance outside that range raises an error. Exact zero ``q`` yields zero
modelled remainder. A calibration consisting entirely of zero ``q``
supplies no coefficient likelihood and retains the prior.

Set ``target_order`` to predict the omitted contribution up to a specified
finite perturbative order. A geometric model without a target sums the
modelled geometric tail. A factorial model without a target gives an
asymptotic first-omitted-term proxy. The returned target label records the
interpretation. Such a proxy requires a separate coverage check on the
physical models, observables and parameter ranges in use. A breakdown
diagnostic refuses an interval if the latest term is already increasing,
if the inferred next factorial term is increasing, or if a requested
infinite geometric tail does not converge. The diagnostics use the
included coefficients and supplied model assumption.

When reporting empirical coverage across multiple observables, inspect
each observable's coverage as well as the pooled result. The common
coefficient model can cover the combined test domain while missing
one observable's target.

Attach a budget to a point or to a sweep with ``with_error_budget``.
For a sweep, order the prediction by the point coordinates from its
``totals()`` table after removing the order column. The additional
``trunc_sd``, ``num_err``, and ``breakdown`` columns annotate the last
included order at each point. The numerical estimate retains the
meaning of the selected integrator's diagnostic. An optional
``c_table_delta`` records a separate measured C-table refinement
difference. Numerical, table and truncation quantities are available
separately so a downstream likelihood can model their dependence.

Padé intervals from four perturbative orders
--------------------------------------------

For signed, decreasing orders zero through four,
``PadeTruncationModel`` provides marginal intervals centered on the
`[2/2]` Padé resummation. Fit on separate rows of perturbative coefficients
for the observable and parameter range of interest. The fit calibrates the
ratio of the last two changes in the `[1/1]`, `[1/2]`, `[2/2]` predictions.
It uses no higher orders or full solution during calibration.

.. code-block:: python

   from sft_wick.uq import PadeTruncationModel, with_error_budget

   model = PadeTruncationModel.fit(calibration_terms)
   terms = [[result.by_order[k] for k in range(5)]]
   prediction = model.predict(terms)
   interval = prediction.estimates[0].interval(0.95)
   annotated = with_error_budget(result, prediction)

The Padé path requires a positive continued fraction and flags unresolved
or inadmissible prefixes. The intervals have been validated in the tested
stationary stable cubic drift models. Check coverage independently for a
new observable or parameter range. Marginal calibration supplies the
resummed center and radii without a joint covariance or a posterior
standard deviation. Read the radii from the prediction or point budget.
For a sweep, ``sweep.error_budgets`` maps each final-order row key to its
budget. The keys follow the coordinate column order in ``totals()``.
