sft-wick: Feynman-Diagram Expansion for Stochastic Field Theories
=================================================================

**sft-wick** automates perturbative calculations for **stochastic (partial)
differential equations** in the Martin-Siggia-Rose (MSR) response-field
formalism.  It starts from a Langevin-type field equation: a deterministic
drift plus noise that may be non-Gaussian and spatially correlated.  From
that it builds the interaction action, applies Wick's theorem to expand
arbitrary field moments order by order, and writes every term using just two
two-point propagators, the correlation function
:math:`C = \langle\phi\phi\rangle` and the response (Green's) function
:math:`R = \langle\phi\psi\rangle`.

.. math::

   \langle \mathcal{O} \rangle_S
   = \sum_{n=0}^{N} \frac{(-1)^n}{n!}\,
     \langle \mathcal{O}\, S_{\mathrm{int}}^{\,n} \rangle_{S_0}

.. admonition:: Source code, paper and citation

   - **Source code and issue tracker:**
     `github.com/StatFieldTheory/sft-wick <https://github.com/StatFieldTheory/sft-wick>`_
   - **Paper:** Z. Zhang, *sft-wick: A formalism and package for
     Feynman-diagram expansion and evaluation in stochastic field
     theories*, `arXiv:2606.19480 <https://arxiv.org/abs/2606.19480>`_.
     It gives the formalism, the algorithm and the validation in full.
   - **Citing:** if you use sft-wick, please cite the paper.  The BibTeX
     entry and the Zenodo software DOI are on :doc:`citing`.

Key Features
------------

- **Three-layer API**, one abstraction per layer: L0 symbolic / L1
  workflow (``System``, ``Expansion``, ``Propagators``,
  ``SweepResult``) / L2 YAML + CLI (``sft-wick run config.yaml``).
- **No SymPy dependency**: custom lightweight expression tree with exact
  rational arithmetic via ``fractions.Fraction``.
- **MSR-optimised contraction**: exploits the constraint
  :math:`\langle\psi\,\psi\rangle = 0` to skip vanishing pairings entirely.
- **Feynman diagram generation**: ``networkx``-based graph representation
  with ``matplotlib`` rendering (correlation :math:`C` as solid blue lines,
  response :math:`R` as dashed red arrows).
- **LaTeX output**: every expression renders to publication-ready LaTeX,
  with configurable propagator names.
- **Numerical evaluation**: scrambled Sobol QMC with causal simplex mapping,
  tensor-product Gauss-Legendre, and
  adaptive quadrature; separable / rotational / general spatial
  homogeneity modes; optional closed-form C bypass.
- **Matrix-valued R and off-diagonal C**: every integrator evaluates
  a dense response, and the C tables hold all :math:`C_{ab}`.
- **Multiplicative noise**: Itô at L0 and L1, Stratonovich at L1 through
  its Itô form.
- **n-point observables**: swept from the L1 API and from YAML, one
  component index per operator.
- **Time-dependent linear operator** and **spacetime-dependent
  non-local couplings** both supported end-to-end through the L1
  API, alongside **tabulated propagators** (``TabulatedR``, ``TabulatedC``).
- **WickIR and independent verification**: versioned IR (``sft_wick.ir``)
  with SymPy export, typed canonicalisation (built-in or optional
  ``pynauty``), count/value certificates, and an independent second evaluator.
- **Differentiable inference and uncertainty**: ``System.sensitivity``,
  ``MomentPolynomial``, ``path_fisher``, Chebyshev ``MomentPolynomialEmulator``,
  ``sft_wick.uq`` truncation/estimator budgets, and optional ``sft_wick.jax``
  XLA lowering.
- **Extended model classes and resummation**: ``Hawkes``, ``Campbell``,
  ``RandomCoupling`` (quenched disorder), ``NetworkSystem``, coloured
  multiplicative noise, ``self_energy``/``skeleton`` targets, series
  diagnostics (``sft_wick.resum``), and TCL resummation.
- **Reproducible workflows and local services**: ``RunRecord`` &
  ``sft-wick verify``, Unix-socket warm service (``sft-wick serve``),
  free-threaded execution (``executor="threads"``), and optional
  ``sft-wick[mcp]`` server.

Quick Start (L2, config file)
-----------------------------

The recommended entry point for any new analysis.  Write a YAML config
once, run it from the shell, iterate with ``--override`` or edits.  The
CLI registers automatically on install.  One command writes a small
config to the current directory and runs it in a few seconds, with a
progress bar:

.. code-block:: bash

   sft-wick quickstart

The file it writes (``examples/quickstart.yaml`` in the repository):

.. code-block:: yaml

   system:
     field: {name: phi, n_components: 2}
     linear: {type: diagonal, gamma: [1.0, 1.0]}
     vertices:
       - name: F
         coupling:                              # bare F; MSR factor
           - [[0.0, 0.0], [0.0, 1.0]]           # applied automatically
           - [[0.0, 0.5], [0.5, 0.0]]
     noise:
       kappa2:
         type: separable_translation
         temporal: {type: exponential, lam: 0.05, sigma_t: 0.3}
         spatial:  {type: exponential, sigma_x: 1.0}

   expand:
     observable: ["phi_a(x)", "phi_b(y)"]
     orders: [0, 2]

   propagators:
     t_max: 5.0
     n_grid_t: 60
     c_closed_form: auto      # built-in closed form for this kernel family

   sweep:
     positions_grid: {x: [0.0], y: [0.0, 0.5, 1.5]}
     t_final_grid: [1.0, 5.0]
     component_pairs: [[0, 0], [1, 1]]
     n_samples: 4096
     seed: 42

   output:
     - {type: table, format: markdown}

.. code-block:: bash

   sft-wick run quickstart.yaml
   sft-wick run quickstart.yaml --override sweep.seed=7
   sft-wick run quickstart.yaml --dry-run       # validate + cost estimate
   sft-wick run quickstart.yaml --quiet         # no progress bars

See :doc:`user_guide/workflow` for the complete YAML schema, the
"Choosing an integrator" decision matrix and the cost drivers, and
``examples/demo1_config.yaml`` / ``examples/demo2_config.yaml`` for
the fuller sweeps behind the paper's figures (orders up to 4, a
non-local :math:`\kappa^{(3)}` vertex with a dynamic coupling).
``examples/demo3/config_FK.yaml`` (order 2) and
``examples/demo3/config_F3K.yaml`` (order 4) run the interacting
channels of the filtered-Poisson (shot) noise demo through the same
CLI; see :doc:`verification/index` for what each demo establishes.

Quick Start (L1, Python, for programmatic use)
----------------------------------------------

The same workflow expressed directly in Python.  Use this when
embedding the pipeline inside a larger script:

.. code-block:: python

   import numpy as np
   import sft_wick as sw

   F = np.zeros((2, 2, 2))
   F[0, 1, 1] = 1.0
   F[1, 0, 1] = F[1, 1, 0] = 0.5

   system = sw.System(
       field=sw.FieldSpec("phi", n_components=2),
       linear=sw.DiagonalA(gamma=[1.0, 1.0]),
       vertices=[sw.LocalVertex("F", coupling=F)],   # bare F
       noise=sw.GaussianNoise(kappa2=sw.SeparableTranslation(
           temporal=sw.ExponentialTemporal(lam=0.05, sigma_t=0.3),
           spatial=sw.ExponentialSpatial(sigma_x=1.0),
       )),
   )

   expansion = system.expand(("phi_a(x)", "phi_b(y)"),
                             orders=[0, 2, 4])
   props = system.propagators(t_max=15.0, n_grid_t=60)

   sweep = expansion.sweep(
       props,
       positions_grid={"x": [0.0], "y": [0.0, 0.5, 1.0, 2.5]},
       t_final_grid=[1.0, 15.0],
       component_pairs=[(0, 0), (1, 1)],
   )

   print(sweep.totals())

For the L0 symbolic API (fine-grained control over individual
pairings, canonical forms, custom simplification), see
:doc:`user_guide/index`.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   installation
   package_structure
   theory/index
   getting_started
   user_guide/index
   examples/index
   verification/index
   verification/oracle
   verification/diagram_hierarchy
   verification/mutation
   verification/parent_gate
   Release drift 0.7.0 to 0.8.0 <verification/v080/release_drift>
   Release drift 0.6.1 to 0.7.0 <verification/release_drift>
   verification/catalog
   api/index
   citing
   contributing
   changelog

Indices and Tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
