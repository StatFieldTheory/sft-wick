API Reference
=============

Public entry points for the workflow, numerical evaluation, inference and
symbolic expansion.

The top-level package re-exports the main workflow and L0 types and functions.
For example:

.. code-block:: python

   from sft_wick import Field, Vertex, Action, compute_moment

Import ``ConfigError`` and ``ConfigWarning`` from ``sft_wick.workflow``.
The examples below give the module path for feature-specific helpers.
See :doc:`../package_structure` for the relationship between public imports,
implementation modules and the standalone verification tools.

.. toctree::
   :maxdepth: 2
   :caption: L1 + L2 user-facing workflow API

   workflow
   path_fisher
   moment_derivatives
   emulator
   uq
   ir
   resum
   certified
   closed_forms
   estimate
   jax
   mcp

.. toctree::
   :maxdepth: 2
   :caption: L0 raw API

   fields
   expressions
   vertices
   action
   wick
   propagators
   spectral
   quadratic
   campbell
   disorder
   hawkes
   network
   white_cumulant
   selfconsistency
   perturbation
   certificate
   simplify
   evaluate
   diagrams
   drawing
   drawing_tikz
   render_style
   indices
   latex
   util
   progress
