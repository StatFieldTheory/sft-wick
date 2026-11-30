``sft_wick.expressions``: Symbolic Expression Tree
=====================================================

All expression types are frozen dataclasses, immutable and hashable.
Uses exact rational arithmetic via ``fractions.Fraction``.

.. autosummary::
   :nosignatures:

   ~sft_wick.expressions.Expr
   ~sft_wick.expressions.Rational
   ~sft_wick.expressions.Symbol
   ~sft_wick.expressions.Propagator
   ~sft_wick.expressions.Sum
   ~sft_wick.expressions.Product
   ~sft_wick.expressions.SumOverIndex
   ~sft_wick.expressions.IntegralOver
   ~sft_wick.expressions.KroneckerDelta
   ~sft_wick.expressions.DiracDelta
   ~sft_wick.expressions.TimeDelta
   ~sft_wick.expressions.ImaginaryUnit
   ~sft_wick.expressions.apply_response_phase

.. automodule:: sft_wick.expressions
   :no-members:

.. autoclass:: sft_wick.expressions.Expr

.. autoclass:: sft_wick.expressions.Rational

.. autoclass:: sft_wick.expressions.Symbol

.. autoclass:: sft_wick.expressions.Propagator

.. autoclass:: sft_wick.expressions.Sum

.. autoclass:: sft_wick.expressions.Product

.. autoclass:: sft_wick.expressions.SumOverIndex

.. autoclass:: sft_wick.expressions.IntegralOver

.. autoclass:: sft_wick.expressions.KroneckerDelta

.. autoclass:: sft_wick.expressions.DiracDelta

.. autoclass:: sft_wick.expressions.TimeDelta

.. autoclass:: sft_wick.expressions.ImaginaryUnit

.. autofunction:: sft_wick.expressions.apply_response_phase

.. autodata:: sft_wick.expressions.ZERO

.. autodata:: sft_wick.expressions.ONE

.. autodata:: sft_wick.expressions.MINUS_ONE

.. autodata:: sft_wick.expressions.I
