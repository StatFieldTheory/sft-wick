API Reference
=============

Find the Python interface for the part of the calculation you are working on.
The main workflow and symbolic types are re-exported at the package level.
For example:

.. code-block:: python

   from sft_wick import Field, Vertex, Action, compute_moment

Import ``ConfigError`` and ``ConfigWarning`` from ``sft_wick.workflow``.
The :doc:`../package_structure` explains how the public interfaces map to
the symbolic and numerical engine.

.. toctree::
   :maxdepth: 1

   run_workflows
   define_symbolic_models
   evaluate_expansions
   model_families
   inference_and_analysis
   render_and_export
   interchange_and_verification
