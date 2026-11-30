"""Display and drawing methods for public results and workflows."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._core.diagrams import _is_zero
from ._core.expressions import Rational, i_power, latex_integral, latex_sum

if TYPE_CHECKING:
    from matplotlib.figure import Figure


class ResultDrawing:
    def to_latex(self) -> str:
        """Generate LaTeX for the full result, order by order.

        When diagram terms are available (the default ``collect_topology=True``
        path), each order is rendered as a sum of fully-wrapped diagram
        contributions, with summation indices, integration variables,
        response phase and prefactor all explicit.

        Falls back to the raw symbolic expression when diagram terms are
        not populated.

        Returns:
            A multi-line string with one ``O(n): <latex>`` line per
            non-zero order.
        """
        lines: list[str] = []
        for n in sorted(self.order_terms.keys()):
            dts = self.diagram_terms_by_order.get(n, [])
            if dts:
                term_strs = [dt.to_latex() for dt in dts]
                combined = (
                    " + ".join(term_strs)
                    if len(term_strs) == 1
                    else " \\\\\n    + ".join(term_strs)
                )
                lines.append(f"O({n}): {combined}")
            else:
                expr = self.order_terms[n]
                if not _is_zero(expr):
                    lines.append(f"O({n}): {expr.to_latex()}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.to_latex()

    def draw_diagrams(self, order: int | None = None, **kwargs) -> "Figure | None":
        """Draw Feynman diagrams using matplotlib.

        Topologically identical diagrams are drawn only once, with a
        ``×N`` multiplicity label when *N* > 1.

        Args:
            order: If given, draw only diagrams at this perturbative
                order.  Otherwise draw all diagrams.
            **kwargs: Forwarded to :class:`~sft_wick.drawing.DiagramRenderer`
                (e.g. ``figsize``).  Grid-level options accepted by
                :meth:`~sft_wick.drawing.DiagramRenderer.draw_all`
                (``ncols``, ``suptitle``, ``suptitle_kwargs``,
                ``subtitle_fn``, ``shared_legend``, ``wspace``,
                ``hspace``, ``show``, ``external_labels``) are forwarded
                there instead.

        Returns:
            The matplotlib ``Figure`` containing the rendered diagrams,
            or ``None`` when there are no diagrams.  Returning the figure
            makes the method display reliably as the final expression in
            notebooks and lets scripts call ``fig.savefig(...)``.
        """
        from collections import OrderedDict

        from .diagrams import FeynmanDiagram
        from .drawing import DiagramRenderer

        draw_all_keys = {
            "ncols",
            "suptitle",
            "suptitle_kwargs",
            "subtitle_fn",
            "shared_legend",
            "wspace",
            "hspace",
            "show",
            "external_labels",
        }
        draw_all_kwargs = {
            key: kwargs.pop(key) for key in list(kwargs.keys()) if key in draw_all_keys
        }

        renderer = DiagramRenderer(**kwargs)
        if order is not None:
            diagrams = self.diagrams_by_order.get(order, [])
        else:
            diagrams = []
            for o in sorted(self.diagrams_by_order.keys()):
                diagrams.extend(self.diagrams_by_order[o])

        if not diagrams:
            print("No diagrams to draw.")
            return

        # Build FeynmanDiagram objects and deduplicate by canonical form
        fd_list = [d.to_feynman_diagram() for d in diagrams]

        groups: OrderedDict[tuple, list[FeynmanDiagram]] = OrderedDict()
        for fd in fd_list:
            key = fd.canonical_form()
            if key not in groups:
                groups[key] = []
            groups[key].append(fd)

        unique_diagrams = [group[0] for group in groups.values()]
        multiplicities = [len(group) for group in groups.values()]

        return renderer.draw_all(
            unique_diagrams,
            multiplicities=multiplicities,
            **draw_all_kwargs,
        )


class TermDisplay:
    def to_latex(self) -> str:
        r"""Full LaTeX representation including summations, integrals, and phase.

        Renders the complete contribution::

            \sum_{i_0} ... \int dy_0 ... coeff × (coupling) × propagators

        where *coeff* combines the rational prefactor and the MSR phase
        ``(-i)^{n_R}`` into a single coefficient.  The phase is left out
        when the term was built with ``response_phase=False``.
        """
        body_parts: list[str] = []

        # --- combined coefficient: rational_prefactor × (-i)^n_response ---
        coeff_latex = _coeff_latex(
            self.rational_prefactor,
            self.n_response if self.response_phase else 0,
        )
        if coeff_latex:
            body_parts.append(coeff_latex)

        body_parts.append(f"({self.coupling_sum.to_latex()})")
        body_parts.extend(delta.to_latex() for delta in self._time_deltas())
        for p in self.propagators:
            body_parts.append(p.to_latex())
        body = " ".join(body_parts)

        # --- wrap with integrals (innermost first in the list) ---
        for var in reversed(self.integration_vars):
            body = latex_integral(var) + body

        # --- wrap with summations (innermost first in the list) ---
        for name, dim in reversed(self.summation_indices):
            body = latex_sum(name, dim) + body

        return body

    def __repr__(self) -> str:
        return self.to_latex()


class DiagramDrawing:
    def to_feynman_diagram(self):
        """Construct a :class:`~sft_wick.diagrams.FeynmanDiagram` from this record.

        Returns:
            A fully-constructed ``FeynmanDiagram`` graph with external
            nodes, vertices, and propagator edges.
        """
        from .diagrams import FeynmanDiagram

        return FeynmanDiagram.from_pairing(
            self.observable_ops,
            self.vertex_instances,
            self.pairing,
        )


class ExpansionDrawing:
    def plot(self, order: int, i: int = 0, **kwargs):
        """Render the ``i``-th diagram at ``order`` via the package's
        :class:`DiagramRenderer`.

        Args:
            order: Perturbative order to look up in :attr:`raw_result`.
            i:     Index of the diagram within that order.
            **kwargs: Renderer-level kwargs (``figsize``, ``style``,
                ``external_label_fn``, ``vertex_label_fn``,
                ``label_format``) plus per-call ``draw`` kwargs
                (``ax``, ``title``, ``external_labels``,
                ``vertex_labels``, ``positions``, ``show_legend``).

        Returns:
            The matplotlib :class:`~matplotlib.figure.Figure`
            containing the rendered diagram.
        """
        from sft_wick import DiagramRenderer

        renderer_keys = {
            "figsize",
            "style",
            "external_label_fn",
            "vertex_label_fn",
            "label_format",
        }
        renderer_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in renderer_keys}
        fd = self.raw_result.diagrams_by_order[order][i].to_feynman_diagram()
        renderer = DiagramRenderer(**renderer_kwargs)
        ax = renderer.draw(fd, **kwargs)
        return ax.figure


def _coeff_latex(pref: Rational, n_response: int) -> str:
    r"""Render ``rational_prefactor × (-i)^{n_response}`` as a single LaTeX token.

    Combines the sign of the rational with the phase so that the output
    is a clean fraction like ``\frac{\mathrm{i}}{6}`` rather than two
    separate tokens ``\mathrm{i} -\frac{1}{6}``.
    """
    from fractions import Fraction

    # The phase as (real_sign, is_imag).
    phase = i_power(-n_response)
    phase_sign = int(phase.real + phase.imag)
    is_imag = phase.imag != 0

    # Effective rational = pref × phase_sign  (absorb sign into numerator)
    f = Fraction(pref.numerator * phase_sign, pref.denominator)
    num, den = abs(f.numerator), f.denominator
    negative = f < 0

    # Build the numerator string
    if is_imag and num == 1:
        num_str = r"\mathrm{i}"
    elif is_imag:
        num_str = rf"{num}\,\mathrm{{i}}"
    else:
        num_str = str(num)

    # Assemble
    sign = "-" if negative else ""
    if num == 0:
        return "0"
    if den == 1 and num_str == "1" and not is_imag:
        # coefficient is ±1 → omit (sign is still prepended if negative)
        return f"{sign}1" if negative else ""
    if den == 1:
        return f"{sign}{num_str}"
    return rf"{sign}\frac{{{num_str}}}{{{den}}}"
