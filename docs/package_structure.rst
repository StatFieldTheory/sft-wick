Package structure
=================

The YAML CLI and the Python workflow both use a
:class:`~sft_wick.workflow.system.System` to specify the model. Run the
:doc:`quickstart` to see the CLI in action or read the
:doc:`user_guide/workflow` for the Python interface.

From model to results
---------------------

.. only:: html

   `Open the interactive architecture diagram <_static/architecture/architecture.html>`_

   .. image:: _static/architecture/preview-light.svg
      :class: only-light
      :alt: YAML or Python specifies a System. Wick expansion produces diagrams, and time integration combines the diagrams with their propagators to compute moments.
      :width: 100%

   .. image:: _static/architecture/preview-dark.svg
      :class: only-dark
      :alt: YAML or Python specifies a System. Wick expansion produces diagrams, and time integration combines the diagrams with their propagators to compute moments.
      :width: 100%

..
   The diagram source is _static/architecture/architecture.json. From the
   repository root, regenerate the viewer with Archify 2.17.0-dev.1 to include
   the responsive layout, first-frame reveal, and Read the Docs version menu:
   python tools/render_docs_architecture.py /path/to/archify
   Export the SVG once in each color mode for preview-light.svg and
   preview-dark.svg.

1. :meth:`~sft_wick.workflow.system.System.expand` builds the interaction
   action and applies Wick's theorem to produce the diagram terms. You can
   use the terms to draw :doc:`Feynman diagrams <user_guide/diagrams>` or
   :doc:`export LaTeX <user_guide/latex_output>`.
2. :meth:`~sft_wick.workflow.system.System.propagators` prepares the response
   :math:`R` and correlation :math:`C` used by the numerical evaluator.
3. :meth:`~sft_wick.workflow.expansion.Expansion.evaluate` computes moments
   at one point in the parameter grid. :meth:`~sft_wick.workflow.expansion.Expansion.sweep`
   repeats the evaluation over a grid of positions, times and component
   combinations. The results retain the individual diagram contributions.

Modules and public imports
--------------------------

See the :doc:`api/index` for import paths and signatures.

.. list-table::
   :header-rows: 1

   * - Location
     - Responsibility
   * - ``sft_wick.workflow``
     - Model specifications, expansion, propagator construction, sweeps,
       YAML validation, the CLI and reproducible run records.
   * - ``sft_wick._core``
     - Internal implementation of symbolic types, Wick contractions and
       shared numerical rules. Import through the public paths, such as
       ``sft_wick.fields``, ``sft_wick.wick`` and ``sft_wick.evaluate``.
   * - ``sft_wick.ext``
     - Lazily loaded model and analysis extensions, including correlated
       noise, self-energy products, resummation and certified evaluation.
       Supported imports are linked from the :doc:`api/index`.
   * - ``sft_wick.ir``, ``sft_wick.jax``
     - Versioned WickIR interchange and optional JAX/XLA lowering of
       supported diagrams. See :doc:`user_guide/wickir`.
   * - ``sft_wick.emulator``, ``sft_wick.uq``
     - Moment surrogates, uncertainty budgets and inference utilities.
       See :doc:`user_guide/moment_inference` and :doc:`user_guide/truncation`.
   * - ``sft_wick.mcp``
     - Optional stdio tools using the warm workflow engine in-process.
       See :doc:`api/mcp`.
   * - ``validation/``
     - Source-distribution verification tools, including the standalone NumPy
       WickIR evaluator in ``validation/wickir_eval/``. Obtain these tools from
       the repository or sdist when you need an independent evaluator.

The wheel installs ``sft_wick`` and its command-line entry points. Install
the extras listed in :doc:`installation` to use optional backends or servers.
