Upgrading workflows and reusing results
========================================

Moving from 0.8 to 0.9
-----------------------

Check existing results that use ``CustomImpulse`` or a white-noise
``sigma2`` with ``type: callable_module``. Earlier versions inferred spatial
symmetry from the coloured noise alone. If the white noise depends on
absolute position, different points could incorrectly share a variance.
Rebuild the covariance tables and recompute affected results. The
:doc:`comparison with 0.8.1 </verification/v090/release_drift>` includes
an explicit ``general`` calculation as a control.

The new default for a custom impulse is ``propagators.homogeneity: general``.
Remove ``r_max``, ``n_grid_r`` and ``n_grid_cos`` to use the lazy general
cache. To keep an existing grid, set ``homogeneity`` to ``translation``
for a separation grid or ``rotation`` for an angular grid **only if both
noise kernels have that symmetry**. You can also request ``general`` in
0.8.1 when checking earlier results.

Remove ``SFT_WICK_STRICT`` from your environment and job scripts. Starting
with 0.9 the loader rejects unknown keys even when the variable is set
to ``0``. Check each trusted input before launching a long sweep. Validation
can import code named in the configuration.

.. code-block:: console

   $ sft-wick validate config.yaml
   $ sft-wick validate config.yaml --print-resolved
   $ sft-wick run config.yaml --dry-run

The first command checks the configuration and builds the system. Use the
second to inspect the effective settings. Keep the original YAML as your
input. The resolved summary is for inspection. The dry run includes timing
probes and can perform numerical work.

If a check fails, use the reported path to find the offending value.

* For a typo such as ``system.t_mni``, check the original resolved settings
  before renaming it to ``system.t_min``. If necessary, inspect them with
  ``sft-wick validate config.yaml --print-resolved`` in the original 0.8
  environment with the original overrides. A permissive run may have
  ignored the supplied value. Use the old effective value to reproduce
  the calculation. Run a separate comparison for the intended value.
* Supply strings for ``system.field.name``, ``propagators.c_closed_form_attr``
  and column names in ``output``. Omit the covariance attribute to use
  ``C_fn``. Quote text that a YAML reader would interpret as a number or
  a boolean. Optional columns that allow ``null`` still accept it.
* Use YAML lists for grouped vertex ``fields``, ``leg_groups`` and
  ``group_lags``, and for multiplicative noise ``vertex_names`` and
  ``drift_names``. For linear multiplicative noise, write
  ``vertex_names: [G, H]``. A string such as ``GH`` used to be split
  into characters, and a mapping could be read as a sequence of keys.
* Generate the editor schema with ``sft-wick schema``. Use ``validate`` as
  the final check for model constraints, related fields and external data.

Proposed compatibility policy for 1.x
--------------------------------------

0.9 is the migration release. The following commitments are intended to
start at 1.0. They apply to documented uses of the public interfaces.

* **YAML and CLI (L2).** Valid workflows retain their meaning, including
  defaults that select a physical observable. Keep documented commands,
  flags and exit behavior. Human-readable progress messages and layout
  may change. A new check may reject an invalid model or malformed input.
* **Python workflows (L1).** Preserve supported calls, keyword names and
  result semantics for the documented workflow API, including ``System``,
  ``Expansion``, ``Propagators`` and ``SweepResult``. For example, the
  default observable fixes external times at the final time.
  ``integrate_over="all"`` requests integration over every external time.
* **Symbolic API (L0) and solvers.** Keep documented imports, constructors
  and operations such as ``Field``, ``Vertex``, ``Action``, ``compute_moment``
  and ``solve_self_consistency``. The fixed-point solver remains available
  without installing Dyson or JAX. Private helpers, internal caches and
  features explicitly introduced as experimental may change.
* **Deprecation.** Announce a replacement and give users at least one
  full minor release to migrate. Keep stable interfaces callable for the
  rest of 1.x. Breaking changes to these interfaces require a major release.

Archived data and numerical changes
-----------------------------------

* Preserve reading of ``wickir/v1`` and ``wickir/v1.1`` diagrams. The
  independent NumPy evaluator supports the subset described in
  :doc:`wickir`. It cannot replay grouped or delayed v1.1 records.
* Preserve reading of ``sft-wick/run-record/v1`` and
  ``sft-wick/run-record/v2`` for supported workflows. New records use v2.
  Use ``sft-wick verify record.json`` for trusted records with inline
  inputs. For records with Python sources, also supply
  ``--trusted-source-root path/to/local/sources`` as described in
  :doc:`workflow`. A v1 record cannot establish build identity. Keep the original
  environment for exact reproduction. Pickles and working caches are
  outside this interchange policy.
* A numerical correction may change results. Document the affected cases
  and measure the change against an independent reference. For a change
  of default algorithm, compare matched physical rows and record the
  tolerances and evidence described in :doc:`version_comparison`. Only
  rows marked ``bitwise`` carry a byte-identity claim for that comparison.
