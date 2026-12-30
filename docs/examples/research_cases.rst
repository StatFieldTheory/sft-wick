Reproduce research examples
===========================

For a self-contained numerical example, run
:doc:`notebook_rendered`. The research notebooks below also need
simulation data and helper modules from the repository.

The research demos in the repository compare complete calculations
against simulation or exact references. Use the example files from the
sft-wick version you run so the configuration and any helper modules
match. From the repository root, for example:

.. code-block:: bash

   sft-wick run examples/demo1_config.yaml

Compare with simulation
-----------------------

- **Gaussian driving.** Run the `Gaussian workflow YAML`_ for a
  two-component Langevin model, and use the `Gaussian analysis notebook`_
  to compare the perturbative prediction with direct simulation.
- **Non-Gaussian driving.** Run the `non-Gaussian workflow YAML`_ to include
  a non-local third cumulant, and use the `non-Gaussian analysis notebook`_
  for the simulation comparison.
- **Filtered Poisson noise.** The `shot-noise demo`_ includes both a
  free-field case checked against a closed form and simulation, and an
  interacting case checked against simulation. Its `order-2 YAML`_ and
  `order-4 YAML`_ run the interacting calculation.

Compare with an exact reference
-------------------------------

- `Demo 4`_ covers compound-Poisson noise with distinct points and components.
- `Demo 5`_ covers additive and multiplicative white noise.
- `Demo 6`_ covers repeated non-local vertices and interacting drifts.
- `Demo 7`_ covers observables at different positions, angles and times.
- `Demo 8`_ covers time-dependent coefficients and non-exponential dynamics.

See the :ref:`verification results <verification-demos>`
for the reference, numerical agreement and limitations of each case.

.. _Gaussian workflow YAML: https://github.com/StatFieldTheory/sft-wick/blob/main/examples/demo1_config.yaml
.. _Gaussian analysis notebook: https://github.com/StatFieldTheory/sft-wick/blob/main/examples/demo1/analysis.ipynb
.. _non-Gaussian workflow YAML: https://github.com/StatFieldTheory/sft-wick/blob/main/examples/demo2_config.yaml
.. _non-Gaussian analysis notebook: https://github.com/StatFieldTheory/sft-wick/blob/main/examples/demo2/analysis.ipynb
.. _shot-noise demo: https://github.com/StatFieldTheory/sft-wick/tree/main/examples/demo3
.. _order-2 YAML: https://github.com/StatFieldTheory/sft-wick/blob/main/examples/demo3/config_FK.yaml
.. _order-4 YAML: https://github.com/StatFieldTheory/sft-wick/blob/main/examples/demo3/config_F3K.yaml
.. _Demo 4: https://github.com/StatFieldTheory/sft-wick/tree/main/examples/demo4
.. _Demo 5: https://github.com/StatFieldTheory/sft-wick/tree/main/examples/demo5
.. _Demo 6: https://github.com/StatFieldTheory/sft-wick/tree/main/examples/demo6
.. _Demo 7: https://github.com/StatFieldTheory/sft-wick/tree/main/examples/demo7
.. _Demo 8: https://github.com/StatFieldTheory/sft-wick/tree/main/examples/demo8
