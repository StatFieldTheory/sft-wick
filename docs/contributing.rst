Contributing
============

This page describes how to set up the development environment and the
key design invariants to respect.


Development Setup
-----------------

.. code-block:: bash

   git clone https://github.com/StatFieldTheory/sft-wick.git
   cd sft-wick
   pip install -e ".[dev,docs]"
   pytest tests/ -v


Running Tests
-------------

.. code-block:: bash

   # Default: every test except the slow benchmarks and the heavy tests,
   # on all cores (pytest-xdist, from the dev extra)
   pytest tests/ -n auto --dist worksteal

   # What CI runs: the heavy tests (10 s or more each) included
   pytest tests/ -m "not slow" -n auto --dist worksteal

   # Single file
   pytest tests/test_wick.py -v

   # Single test by name
   pytest tests/test_wick.py::test_valid_pairings_equals_filtered_all -v

The test suite has **two tiers**:

- *Unit tests* (``test_wick.py``, ``test_simplify.py``, ``test_propagators.py``,
  etc.) covering expressions, fields, propagators, Wick contractions,
  perturbative expansion, and simplification: the per-module tests that
  guard individual functions.
- *Deductive tests* (``test_deductive_expansion.py``,
  ``test_deductive_numerics.py``) that cross-check every transformation
  in the package against an independent reference.  See
  :doc:`/verification/index` for the full overview and rationale.

110+ deductive tests run in ~78 s.  They check each elementary
transformation independently of simulation.


Code Style
----------

- **Frozen dataclasses** for all expression types (immutable, hashable).
- **Type hints** on all public function signatures.
- **Google-style docstrings** (compatible with ``sphinx.ext.napoleon``).
- Standard Python formatting conventions.


Architecture Overview
---------------------

The implementations for Wick expansion, WickIR transport, component contraction,
Gauss–Legendre quadrature and closed-form OU propagation live in
``sft_wick._core``. Public workflows call these same implementations.
The kernel depends only on its own modules and external numerical libraries.
Its regression test copies just this directory into an empty package, expands
two- and four-point moments, round-trips their diagrams through WickIR and
compares both integrators with the integrated Brownian covariance.

The public modules below provide the import paths used by clients.
``sft_wick.evaluate`` adds table-backed caches, callable couplings and solver
dispatch. Sobol sampling lives in ``sft_wick.ext.qmc`` and consumes the same
prepared diagrams as deterministic integration. Plotting enters through the
public diagram and result classes.

The calculation proceeds in this order.

1. :mod:`~sft_wick.fields`: ``Field`` declares a field type;
   ``FieldOperator`` is a concrete instance with a unique UID.

2. :mod:`~sft_wick.vertices` + :mod:`~sft_wick.action`: ``Vertex``
   defines an interaction term; ``VertexInstance`` is a fresh copy with
   non-overlapping indices.  ``Action`` holds a list of vertices.

3. :mod:`~sft_wick.wick`: ``r_vanishes()`` is the vanishing rule of an
   R product.  ``r_classes()`` is the one enumeration of R assignments,
   between spatial labels, and it is lazy.  ``wick_contract_spatial()``
   crosses the classes with C pairings between labels to give spatial
   topologies.  ``generate_valid_pairings()`` lifts each class to its
   operator assignments and crosses them with C pairings between operators,
   and ``wick_contract()`` sums those.

4. :mod:`~sft_wick.propagators`: ``contract_pair()`` maps
   :math:`(\phi,\phi) \to C`, :math:`(\phi,\psi) \to R`,
   :math:`(\psi,\psi) \to 0`, and asks ``r_vanishes()`` about the R.

5. :mod:`~sft_wick.perturbation`: ``compute_moment()`` is the main
   entry point: expands vertex combinations, instantiates vertices,
   calls ``wick_contract_spatial()`` (``wick_contract()`` at order 0 and
   under ``collect_topology=False``), and returns a
   ``PerturbativeResult``.

6. :mod:`~sft_wick.simplify`: multi-pass simplification pipeline.

7. :mod:`~sft_wick.expressions`: custom symbolic expression tree.

8. :mod:`~sft_wick.diagrams` + :mod:`~sft_wick.drawing`: Feynman
   diagram graph representation and matplotlib rendering.


Key Design Invariants
---------------------

When contributing, please respect these invariants:

**Expression immutability.**
  All expression types must be frozen dataclasses.  Never mutate an
  expression after creation.

**UID uniqueness.**
  Every ``FieldOperator`` must receive a unique UID from the global
  counter.  Call ``reset_uid_counter()`` at the start of each test
  for reproducibility.

**IndexContext isolation.**
  Each call to ``compute_moment()`` creates a fresh ``IndexContext``
  per vertex combination to avoid index collisions.

**Canonical R ordering.**
  The response propagator ``R`` always puts the physical field on
  the left: :math:`R_{ij}(x,x') = \langle\phi_i(x)\,\psi_j(x')\rangle`.

**No SymPy dependency.**
  The expression tree is self-contained.  Do not introduce SymPy as a
  dependency.


Adding a New Expression Type
-----------------------------

1. Create a frozen dataclass inheriting from
   :class:`~sft_wick.expressions.Expr`.
2. Implement ``to_latex()``, ``__eq__()``, and ``__hash__()``.
3. Update ``_flatten``, ``_absorb_rationals``, and
   ``_eliminate_zeros`` in :mod:`~sft_wick.simplify` if the new type
   can nest other expressions.
4. Add the type to ``__all__`` in ``__init__.py``.
5. Write tests.


Building Documentation
----------------------

Install Pandoc through your system package manager. From the repository
root, install the docs extra and build with warnings treated as errors:

.. code-block:: bash

   python -m pip install -e '.[docs]'
   python -m sphinx -W --keep-going -b html docs docs/_build/html

Open ``docs/_build/html/index.html`` to review. The docs extra includes JAX
to build the corresponding API reference. Read the Docs uses
``docs/requirements.txt``. Keep the documentation dependencies in that file
and the ``docs`` extra in ``pyproject.toml`` in sync.

Worked tutorials live in ``docs/examples/*.ipynb``. Keep the source
notebooks free of saved output. Sphinx runs each one in a fresh Python
kernel, renders the results and publishes the executed notebook next to
its HTML page. Tag one plotting cell ``nbsphinx-thumbnail`` and make the
figure its last output. Check the gallery and the downloaded copy after
building with ``-E`` to run all tutorials again.


Continuous Integration
----------------------

The ``CI`` workflow (``.github/workflows/ci.yml``) runs on main pushes and
pull requests. It runs the non-slow tests on Python 3.10, 3.11 and 3.12,
with a separate job for the heavy tests on each version, and checks the
built wheel and sdist.


Making a Release
----------------

Releases are published to PyPI automatically by the ``Publish`` workflow
(``.github/workflows/publish.yml``) using `PyPI Trusted Publishing
<https://docs.pypi.org/trusted-publishers/>`_ (OpenID Connect).  There
are **no API tokens or stored secrets**.

``pyproject.toml`` carries the authoritative version, but it is **not the
only file to touch**.  Nothing derives or cross-checks the others, and
nothing in CI fails on a mismatch, so one release commit must update all
of these before the tag is pushed:

- ``pyproject.toml``: the ``version`` field.  It is static
  (``hatchling`` does not derive it, and there is no ``__version__``
  anywhere in ``src/``), so this is the single source the built
  distribution and the installed package metadata take their version
  from.
- ``CITATION.cff``: update the software ``version`` field. Keep the
  journal article in ``preferred-citation`` unchanged across software
  releases. See :doc:`citing` for the preferred reference.
- ``CHANGELOG.md``: turn the ``## Unreleased`` heading into a dated
  one, ``## X.Y.Z - YYYY-MM-DD``.
- ``docs/changelog.rst``: the Sphinx page is a hand-maintained summary
  of ``CHANGELOG.md`` (which stays authoritative); add the new release's
  section so the published docs do not fall behind.

``docs/conf.py`` does **not** need editing: it reads the version from
``pyproject.toml``, and falls back to the installed package's metadata
(``importlib.metadata.version("sft-wick")``) and then to
``0.0.0+unknown``.

The pipeline then has two stages:

#. **Tag → validate.**  Push a ``vX.Y.Z`` tag.  The workflow runs the
   tests and builds + ``twine check``\ s the distribution, but publishes
   nothing.  This dry run confirms the release candidate is healthy.

   .. code-block:: bash

      # after committing the version bump across all four files above:
      git tag v0.2.0
      git push origin v0.2.0

#. **GitHub Release → PyPI.**  Once the tag run is green, publish a
   GitHub Release **from the existing tag**.  The same workflow then runs
   the tests, builds, publishes to `PyPI
   <https://pypi.org/project/sft-wick/>`_, and attaches Sigstore-signed
   artifacts to the release.

   .. code-block:: bash

      gh release create v0.2.0 --generate-notes

.. warning::

   Push the tag first (step 1), then create the release *from that
   existing tag*.  Creating a release from a brand-new tag in GitHub's
   UI fires both the ``push`` and ``release`` events at once; the tag
   (``push``) run only validates, and the ``pypi`` environment reviewer
   gate keeps the actual PyPI upload behind a manual approval either way.

**One-time setup** (already configured for this project):

- A *pending publisher* is registered on `PyPI
  <https://pypi.org/manage/account/publishing/>`_ pointing at repository
  ``StatFieldTheory/sft-wick``, workflow ``publish.yml``, and GitHub
  environment ``pypi``.
- In the repository's *Settings → Environments*, the ``pypi`` environment
  has a **required reviewer**, so the ``publish-pypi`` job pauses for a
  one-click approval before any upload to the immutable PyPI index.

Archiving a milestone on Zenodo
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Routine releases finish with GitHub and PyPI. Keep automatic delivery of
GitHub release events to Zenodo disabled. Archive major releases such as
1.0.0 manually. A release used for a specific published analysis can also
be archived when an immutable software citation is useful.

#. After verifying the release, open the
   `existing Zenodo record <https://doi.org/10.5281/zenodo.20776358>`_
   and check *Versions* for the exact tag. If it already exists, reuse
   its DOI. Otherwise choose *New version* on that record to preserve
   the project DOI and version history.
#. Upload the verified source archive for the tag. Check the file list
   for files carried over from previous versions. Set the version,
   release date and link to the tagged release. Use ``.zenodo.json`` as
   the metadata reference, including the relation to the CPC paper.
#. Review the draft and publish it once. Verify the archived files and
   record the resulting version DOI in the GitHub release notes. Keep
   the paper as the preferred citation.
