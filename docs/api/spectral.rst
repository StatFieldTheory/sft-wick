``sft_wick.spectral``
=====================

Disorder-averaged (spectral) propagators: ``R`` and ``C`` as superpositions of
Ornstein–Uhlenbeck propagators over a spectrum :math:`\rho(h)`.

Use this when the object of interest is the *ensemble-averaged* theory rather
than one instance of the disorder. The effective single-site problem is
scalar, so the :math:`O(N^{\text{rank}})` coupling-index contraction that
dominates a per-instance matrix calculation disappears.

.. warning::

   Using ``spectral_cache`` inside an interacting diagram averages each line
   separately. For a site-local cubic drift, ``QuenchedSpectral`` keeps the
   common orthogonal eigenbasis when calculating the traced variance through
   second order. Its finite-size correction holds the spectrum fixed.

.. automodule:: sft_wick.spectral
   :members:
   :undoc-members:
   :show-inheritance:
