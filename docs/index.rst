.. _sft-wick-feynman-diagram-expansion-for-stochastic-field-theories:

sft-wick
========

.. rst-class:: sft-lead

Compute Feynman diagrams and moments for stochastic field equations in the
Martin–Siggia–Rose formalism.

- **Propagate random initial conditions**, Gaussian or non-Gaussian.
- **Model additive and multiplicative noise** with Gaussian driving.
- **Inject non-Gaussian noise**, white or temporally correlated.
- **Track nonlinear couplings** diagram by diagram.
- **Compute moments and connected correlators** at equal or unequal times.

:ref:`Try an initial kick followed by Poisson noise <driving-cumulants>`
· :ref:`See the MSR derivation <driving-support>`

.. admonition:: Cite sft-wick
   :class: note sft-citation

   .. include:: _static/sft-wick-citation.txt

   :download:`Download BibTeX <_static/sft-wick.bib>` · :doc:`Citation details <citing>` · `Preprint <https://arxiv.org/abs/2606.19480>`_

.. _quick-start-l2-config-file:
.. _sd-tab-item-0:
.. _sd-tab-item-0-content:

Quick Start
-----------

.. code-block:: bash

   pip install sft-wick
   sft-wick quickstart

.. container:: sft-start-actions

   .. button-ref:: quickstart
      :color: primary

      First YAML run

   .. button-link:: _static/architecture/architecture.html
      :color: primary
      :outline:

      Explore architecture

Package architecture
--------------------

.. container:: sft-architecture-preview

   .. image:: /_static/architecture/preview-light.svg
      :class: only-light
      :alt: YAML and Python reach System. Wick expansion and propagator lookup feed numerical integration, while diagram terms also feed plots and LaTeX.

   .. image:: /_static/architecture/preview-dark.svg
      :class: only-dark
      :alt: YAML and Python reach System. Wick expansion and propagator lookup feed numerical integration, while diagram terms also feed plots and LaTeX.

YAML and Python both build a ``System``. Wick expansion produces diagrams,
and numerical evaluation combines them with their propagators to compute
moments. Read more in :doc:`package_structure`.

.. _key-features:
.. _capabilities-at-a-glance:

Where to go
-----------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: User Guide
      :link: user_guide/index
      :link-type: doc

      Define a model, run a workflow, and evaluate or inspect the results.

   .. grid-item-card:: Examples
      :link: examples/index
      :link-type: doc

      Work through a tutorial or reproduce a research case.

   .. grid-item-card:: Theory
      :link: theory/index
      :link-type: doc

      Follow the MSR formalism from Wick contractions to diagrams.

   .. grid-item-card:: Reference
      :link: api/index
      :link-type: doc

      Look up the YAML configuration, Python APIs, and data formats.

   .. grid-item-card:: Verification
      :link: verification/index
      :link-type: doc

      See independent references, benchmark cases, and release comparisons.

   .. grid-item-card:: Project
      :link: project
      :link-type: doc

      Find the paper, citation, seminar, and release notes.

.. _quick-start-l1-python-for-programmatic-use:
.. _sd-tab-item-1:
.. _sd-tab-item-1-content:

Python workflow
---------------

Use the :ref:`Python quick start <python-workflow-quickstart>` to define a
``System`` and run a sweep from a script or notebook.

.. _indices-and-tables:

:ref:`genindex` · :ref:`modindex` · :ref:`search`

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Start here

   quickstart
   installation
   package_structure

.. toctree::
   :hidden:
   :maxdepth: 4
   :caption: Learn and use

   user_guide/index
   examples/index
   theory/index

.. toctree::
   :hidden:
   :maxdepth: 4
   :caption: Look up and verify

   api/index
   verification/index

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Project resources

   project
