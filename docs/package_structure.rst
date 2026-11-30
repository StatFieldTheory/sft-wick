Package structure
=================

Start with :doc:`user_guide/workflow` for YAML and the ``System`` API.
Both paths build the same model specifications and lower them to the symbolic
and numerical engine. The :doc:`api/index` gives import paths and signatures.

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
