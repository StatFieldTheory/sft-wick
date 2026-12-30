The MSR Formalism
=================

The Martin-Siggia-Rose (MSR) formalism (also known as the
Janssen-de Dominicis formalism) provides a field-theoretic framework
for studying stochastic differential equations (SDEs) using
path-integral methods.

From Langevin Equations to Path Integrals
-----------------------------------------

The Langevin equation in the paper has a linear term, a polynomial
interaction and one stochastic driving field :math:`\eta`. Suppressing
spatial arguments, it reads

.. math::

   \partial_t\phi_a = A_{ab}\phi_b + \mathcal F_a[\phi] + \eta_a .

The driving field enters the action through its cumulant generating
functional (paper, Eqs. 4 and 8). With :math:`z=(\boldsymbol x,t)` and
component indices implicit,

.. math::

   \begin{aligned}
   W[i\psi] &= \log\left\langle e^{i\int dz\,\psi\eta}\right\rangle
       = \sum_{m\geq 1} \frac{i^m}{m!}
         \int \kappa^{(m)}(z_1,\ldots,z_m)
         \prod_{j=1}^m [\psi(z_j)\,dz_j] ,\\
   S &= i\int dz\,\psi(\partial_t\phi-A\phi-\mathcal F[\phi])-W[i\psi].
   \end{aligned}

The MSR procedure recasts averages over noise realisations as a
field-theoretic path integral by introducing an auxiliary **response
field** :math:`\psi_i` (sometimes written :math:`\tilde\phi_i` or
:math:`\hat\phi_i`):

.. math::

   \langle \mathcal{O}[\phi] \rangle
   = \int \mathcal{D}\phi\,\mathcal{D}\psi\;
     \mathcal{O}[\phi]\;
     e^{-S[\phi,\psi]}

The two field types in **sft-wick** correspond to:

- :math:`\phi`: the **physical field** (``FieldType.PHYSICAL``)
- :math:`\psi`: the **response field** (``FieldType.RESPONSE``)


.. _driving-support:

Random initial conditions and noise injection
---------------------------------------------

An initial value is an additive kick at :math:`t_0=t_{\min}`. Start at
zero immediately before the kick. Integrating the equation across the
boundary gives the prescribed value at :math:`t_0^+`. A regular nonlinear
drift integrates to zero across this instantaneous jump. The trajectories
then agree for each realisation, including in nonlinear problems.

In the notation of the paper, an initial value :math:`X` gives

.. math::

   \eta(\boldsymbol x,t) = X(\boldsymbol x)\,\delta(t-t_0)
                           + \eta_{\rm bulk}(\boldsymbol x,t).

For an initial kick independent of the later drive, their characteristic
functionals multiply. Taking the logarithm gives

.. math::

   W[i\psi] = W_{\rm bulk}[i\psi] + W_0[i\psi(\cdot,t_0)].

If :math:`K_0^{(m)}` is the initial connected cumulant, the corresponding
term in the driving cumulant is

.. math::

   \kappa^{(m)}(z_1,\ldots,z_m)
     = \kappa_{\rm bulk}^{(m)}(z_1,\ldots,z_m)
       + K_0^{(m)}(\boldsymbol x_1,\ldots,\boldsymbol x_m)
         \prod_{j=1}^m \delta(t_j-t_0) .

Here the last term denotes a point mass in every time argument. Each
integration includes the entire mass at the lower endpoint. Compare
three supports for a scalar drive with unit linear response, a constant
coefficient :math:`k_m` and elapsed time :math:`T`. Their contributions
to the equal-time connected moment of the linear solution are

.. list-table::
   :header-rows: 1

   * - Time support
     - Integrate over
     - Contribution
   * - Continuous
     - One time per leg
     - :math:`k_m T^m`
   * - Equal time
     - One shared time
     - :math:`k_m T`
   * - Fixed at :math:`t_0`
     - No time variables
     - :math:`k_m`

In particular, white noise has a factor :math:`\delta(t_1-t_2)` along
the diagonal. An initial covariance has both times pinned to the origin
of the evolution interval. Only the latter contributes at :math:`T=0`.

Let :math:`G_j=G(t_j,t_0)` be the linear evolution of the value just
after the kick. The response for :math:`t_j>t_0` is :math:`R(t_j,t_0)`,
and :math:`G(t_0,t_0)=I`. This boundary value is distinct from the
Itô self-response :math:`R(t,t)=0`. The rank determines how the
contribution enters the expansion.

* The mean gives the free background :math:`G(t,t_0)\mu_0`. Translate
  local polynomial interactions and reconstruct raw moments about it.
* The free covariance is
  :math:`C(t_1,t_2)=C_{\rm bulk}(t_1,t_2)+G_1 K_0^{(2)}G_2^{\mathsf T}`.
  The paper's Appendix E.2, Eq. (E.1), calls the bulk part
  :math:`\mathcal C`. The workflow's :math:`C` includes both terms once.
* For :math:`m\ge 3`, the action has the standard response-field vertex
  :math:`-i^m K_0^{(m)}\psi(t_0)^m/m!`. Integrating the point masses
  analytically gives :math:`(G_1\otimes\cdots\otimes G_m)K_0^{(m)}` at
  the partner times. Each insertion counts once, regardless of rank.

The workflow accepts spatially constant initial tensors. Correlations
between the kick and later noise would require mixed cumulants with only
some times pinned. The three supports above do not encode these terms.
See :ref:`driving-cumulants` for a worked example.


Free and Interaction Actions
----------------------------

The MSR action splits into a free (Gaussian) part and an interaction part:

.. math::

   S[\phi,\psi] = S_0[\phi,\psi] + S_{\mathrm{int}}[\phi,\psi]

The **free action** :math:`S_0` is quadratic in the fields and determines
the two-point functions (propagators).  The **interaction action**
:math:`S_{\mathrm{int}}` contains all nonlinear terms, the terms
represented by :class:`~sft_wick.vertices.Vertex` objects in
**sft-wick**.


Propagators
-----------

After subtracting the free mean, the two-point functions derived from
:math:`S_0` are:

.. list-table::
   :header-rows: 1
   :widths: 40 20 40

   * - Contraction
     - Propagator
     - Physical meaning
   * - :math:`\langle \phi_i(x)\,\phi_j(x') \rangle_{S_0}`
     - :math:`C_{ij}(x,x')`
     - Correlation (equal-time or two-time)
   * - :math:`\langle \phi_i(x)\,\psi_j(x') \rangle_{S_0}`
     - :math:`-i R_{ij}(x,x')`
     - Response (retarded Green's function)
   * - :math:`\langle \psi_i(x)\,\psi_j(x') \rangle_{S_0}`
     - :math:`0`
     - Vanishes by construction

The :math:`\psi`-:math:`\psi` contraction vanishes as a consequence of
the MSR construction (the noise is integrated out exactly).  **sft-wick**
uses this constraint to enumerate Wick contractions efficiently.

.. note::

   **Convention in sft-wick:** for the response propagator *R*, the
   physical field is always placed on the **left**:

   .. math::

      \langle \phi_i(x)\,\psi_j(x') \rangle_{S_0} = -i R_{ij}(x,x')


Itô Convention and Causality
----------------------------

The response propagator is retarded:
:math:`R(t,t') \propto \Theta(t - t')`.  The **Itô discretisation**
convention sets :math:`\Theta(0) = 0`, which implies:

.. math::

   R(x,x) = 0

This eliminates equal-point response contractions (self-response
tadpoles).  More generally, any closed loop of response propagators
vanishes by causality:

.. math::

   R(a_1,a_2)\,R(a_2,a_3)\,\cdots\,R(a_n,a_1) = 0

because the retarded nature of :math:`R` would require
:math:`t_1 > t_2 > \cdots > t_n > t_1`, which is impossible.

**sft-wick** applies both rules at every contraction.


Response Phase Convention
-------------------------

With the action above, the contraction of a physical field with a
response field carries the phase

.. math::

   \langle \phi_i(a)\,\psi_j(b) \rangle_{S_0}
   = -\mathrm{i}\,R_{ij}(a,b)

When ``response_phase=True`` (the default in
:func:`~sft_wick.perturbation.compute_moment`), each term in the final
result is multiplied by :math:`(-\mathrm{i})^n`, where *n* is the
number of response propagators in that term.  The flag concerns the
symbolic output; integrated numbers always carry this phase.


The Partition Function :math:`Z=1`
-----------------------------------

In the MSR formalism the partition function equals unity:

.. math::

   Z = \int \mathcal{D}\phi\,\mathcal{D}\psi\;
       e^{-S[\phi,\psi]} = 1.

There is therefore no denominator in the perturbative expansion of
moments, and no vacuum diagram subtraction is needed.


Perturbative Expansion
----------------------

Since :math:`Z=1`, the expectation value of an observable
:math:`\mathcal{O}[\phi]` can be expanded directly:

.. math::

   \langle \mathcal{O} \rangle_S
   = \sum_{n=0}^{N} \frac{(-1)^n}{n!}\,
     \langle \mathcal{O}\, S_{\mathrm{int}}^{\,n} \rangle_{S_0}

Each term in the sum involves a Gaussian expectation
:math:`\langle\cdots\rangle_{S_0}`, which is evaluated via **Wick's
theorem** (see :doc:`wick_theorem`).  The function
:func:`~sft_wick.perturbation.compute_moment` implements this expansion
up to any finite order *N*.
