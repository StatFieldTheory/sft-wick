First YAML run
==============

Run a two-point calculation for a two-component stochastic field. The example
uses an interaction between the components and Gaussian noise correlated in
space and time.

Run the bundled example
-----------------------

In an empty working directory, run:

.. code-block:: bash

   pip install sft-wick
   sft-wick quickstart

The command writes ``quickstart.yaml`` to the current directory and runs it.
The run evaluates the two-point moment at three separations, two final times
and two component pairs.

Read the results
----------------

The terminal prints a table with one row per grid point and perturbative order.
These are the first two rows of the bundled run, with ``x = y = 0`` and
component pair ``(0, 0)``.

.. list-table::
   :header-rows: 1

   * - Final time
     - Order
     - Value
   * - 1
     - 0
     - 0.00876821
   * - 1
     - 2
     - 5.07009e-05

Order 0 is the free-theory contribution. Order 2 is the sum of the diagrams
with two interaction vertices at that grid point. The result through order 2
is the sum of these two rows.

Change one parameter
--------------------

Rerun the generated file or override a setting for one run.

.. code-block:: bash

   sft-wick run quickstart.yaml
   sft-wick run quickstart.yaml --override sweep.seed=7
   sft-wick run quickstart.yaml --dry-run

The override changes the Sobol scramble seed. The dry run checks the
configuration and prints a cost estimate.

Example configuration
---------------------

.. literalinclude:: ../examples/quickstart.yaml
   :language: yaml
   :start-at: system:

See :doc:`user_guide/workflow` for the configuration fields and numerical
methods, or open :doc:`package_structure` to follow the calculation through
the package. For a script or notebook, use the
:ref:`Python quick start <python-workflow-quickstart>`.
