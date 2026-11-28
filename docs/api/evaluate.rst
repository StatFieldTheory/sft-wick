``sft_wick.evaluate``: Numerical Evaluation Pipeline
=======================================================

.. automodule:: sft_wick.evaluate
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

Second-order diagram time curves
--------------------------------

The optional diagram ODE builds the entire curve of each second-order
diagram for static local quadratic drift, diagonal linear response and
separable OU noise. It accepts equal or unequal fixed observation times
and optional component-diagonal white noise. One column of the returned
array corresponds to each diagram in expansion order.

.. autofunction:: sft_wick.ext.diagram_ode.solve_diagram_curve
