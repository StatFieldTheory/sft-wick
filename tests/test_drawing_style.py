"""Tests for the matplotlib renderer + style abstractions.

Locks in:

* presets behave (default / publication / grayscale / minimal),
* ``RenderStyle`` is immutable and ``with_*`` helpers return copies,
* ``DiagramRenderer`` honours per-call label overrides, callable
  hooks, and manual position pinning,
* ``draw_all`` no longer calls ``plt.show()`` implicitly,
* the legacy class attribute ``DiagramRenderer.PROP_STYLES`` still
  works for users that monkey-patched it.
"""

from __future__ import annotations

import dataclasses
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from sft_wick import (  # noqa: E402
    Action,
    DiagramRenderer,
    FeynmanDiagram,
    Field,
    LABEL_COMPACT,
    LABEL_FULL,
    LABEL_TIME_F,
    LayoutParams,
    PropagatorStyle,
    RenderStyle,
    default_style,
    grayscale_style,
    minimal_style,
    publication_style,
    compute_moment,
    compute_layout,
    reset_uid_counter,
    Vertex,
)


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

@pytest.fixture
def two_external_diagram() -> FeynmanDiagram:
    fd = FeynmanDiagram()
    e0 = fd.add_external_point(
        label=r"$\phi_a$",
        field_type="physical",
        component="a",
        spatial="x_1",
        full_label=r"$\phi_a(x_1)$",
    )
    e1 = fd.add_external_point(
        label=r"$\phi_b$",
        field_type="physical",
        component="b",
        spatial="x_2",
        full_label=r"$\phi_b(x_2)$",
    )
    v = fd.add_vertex("F")
    fd.add_propagator(e0, v, kind="C")
    fd.add_propagator(v, e1, kind="C")
    return fd


@pytest.fixture
def diagram_with_R(two_external_diagram: FeynmanDiagram) -> FeynmanDiagram:
    fd = two_external_diagram
    v = fd.vertex_nodes[0]
    e0 = fd.external_nodes[0]
    fd.add_propagator(v, e0, kind="R", phi_end=e0, psi_end=v)
    return fd


# ----------------------------------------------------------------------
# RenderStyle / presets
# ----------------------------------------------------------------------

class TestRenderStyle:
    def test_default_style_returns_renderstyle(self):
        s = default_style()
        assert isinstance(s, RenderStyle)
        assert "C" in s.propagators
        assert "R" in s.propagators
        assert s.label_format == LABEL_COMPACT

    def test_publication_style_uses_serif(self):
        s = publication_style()
        rc = s.effective_rcparams()
        assert rc["font.family"] == "serif"
        # usetex defaults off
        assert "text.usetex" not in rc

    def test_publication_style_usetex_flag(self):
        s = publication_style(usetex=True)
        assert s.effective_rcparams()["text.usetex"] is True

    def test_grayscale_style_no_color(self):
        s = grayscale_style()
        for prop in s.propagators.values():
            assert prop.color in {"black", "#000000"}

    def test_minimal_style_hides_legend(self):
        s = minimal_style()
        assert s.show_legend is False

    def test_with_overrides_returns_new_object(self):
        s = default_style()
        s2 = s.with_overrides(show_legend=False)
        assert s is not s2
        assert s.show_legend is True
        assert s2.show_legend is False

    def test_with_propagator_returns_new_object(self):
        s = default_style()
        s2 = s.with_propagator("C", color="black")
        assert s.propagators["C"].color != "black"
        assert s2.propagators["C"].color == "black"
        # other kinds untouched
        assert s2.propagators["R"].color == s.propagators["R"].color

    def test_propagators_mapping_immutable(self):
        s = default_style()
        with pytest.raises(TypeError):
            s.propagators["C"] = PropagatorStyle(  # type: ignore[index]
                color="black", linestyle="solid", linewidth=1.0,
            )

    def test_invalid_label_format_raises(self):
        s = default_style()
        with pytest.raises(ValueError):
            s.with_overrides(label_format="bogus")

    def test_layout_params_frozen(self):
        p = LayoutParams()
        with pytest.raises(dataclasses.FrozenInstanceError):
            p.ext_radius = 5.0  # type: ignore[misc]


# ----------------------------------------------------------------------
# DiagramRenderer
# ----------------------------------------------------------------------

class TestRenderer:
    def test_constructor_backward_compatible(self, two_external_diagram):
        renderer = DiagramRenderer(figsize=(4, 3))
        assert renderer.figsize == (4, 3)
        ax = renderer.draw(two_external_diagram, title="t")
        assert ax.get_title() == "t"
        plt.close("all")

    def test_uses_supplied_style(self, two_external_diagram):
        style = default_style().with_propagator("C", color="#123456")
        renderer = DiagramRenderer(style=style)
        ax = renderer.draw(two_external_diagram)
        # The C edge must use the overridden colour.  FancyArrowPatch
        # stores it via get_edgecolor()/get_facecolor().
        from matplotlib.patches import FancyArrowPatch
        edges = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
        assert edges, "expected at least one edge patch"
        colors = {tuple(round(c, 4) for c in p.get_edgecolor()) for p in edges}
        # 0x12 / 0x34 / 0x56 → 18 / 52 / 86 in /255
        target = (0.0706, 0.2039, 0.3373, 1.0)
        match = any(
            all(abs(a - b) < 0.01 for a, b in zip(c, target))
            for c in colors
        )
        assert match, f"expected #123456 in edge colours, got {colors}"
        plt.close("all")

    def test_external_label_override_dict(self, two_external_diagram):
        renderer = DiagramRenderer()
        e0 = two_external_diagram.external_nodes[0]
        ax = renderer.draw(
            two_external_diagram,
            external_labels={e0: r"$\Phi_{\rm new}$"},
        )
        texts = [t.get_text() for t in ax.texts]
        assert r"$\Phi_{\rm new}$" in texts
        plt.close("all")

    def test_external_label_callable(self, two_external_diagram):
        captured: list[str] = []

        def fn(node_id, attrs):
            captured.append(node_id)
            return f"NODE-{node_id}"

        renderer = DiagramRenderer(external_label_fn=fn)
        ax = renderer.draw(two_external_diagram)
        texts = [t.get_text() for t in ax.texts]
        assert any(t.startswith("NODE-ext_") for t in texts)
        # Both externals visited
        assert len(captured) == 2
        plt.close("all")

    def test_label_format_compact_omits_spatial(self, two_external_diagram):
        renderer = DiagramRenderer(label_format=LABEL_COMPACT)
        ax = renderer.draw(two_external_diagram)
        texts = [t.get_text() for t in ax.texts]
        # Compact form: $\phi_{a}$ — no parentheses
        assert any(t == r"$\phi_{a}$" for t in texts)
        assert not any("(" in t and "x_1" in t for t in texts)
        plt.close("all")

    def test_label_format_full_uses_full_label(self, two_external_diagram):
        renderer = DiagramRenderer(label_format=LABEL_FULL)
        ax = renderer.draw(two_external_diagram)
        texts = [t.get_text() for t in ax.texts]
        assert any("x_1" in t for t in texts)
        plt.close("all")

    def test_label_format_time_f(self, two_external_diagram):
        renderer = DiagramRenderer(label_format=LABEL_TIME_F)
        ax = renderer.draw(two_external_diagram)
        texts = [t.get_text() for t in ax.texts]
        assert any("t_f" in t for t in texts)
        plt.close("all")

    def test_manual_positions_pin_node(self, two_external_diagram):
        renderer = DiagramRenderer()
        e0 = two_external_diagram.external_nodes[0]
        ax = renderer.draw(
            two_external_diagram,
            positions={e0: (-7.5, 1.25)},
        )
        # axis bounds reflect the pinned-far-out node
        assert ax.get_xlim()[0] <= -7.5
        plt.close("all")

    def test_show_legend_false_hides_legend(self, diagram_with_R):
        renderer = DiagramRenderer(
            style=default_style().with_overrides(show_legend=False),
        )
        ax = renderer.draw(diagram_with_R)
        assert ax.get_legend() is None
        plt.close("all")

    def test_show_legend_per_call_override(self, diagram_with_R):
        renderer = DiagramRenderer()  # default style: show_legend=True
        ax = renderer.draw(diagram_with_R, show_legend=False)
        assert ax.get_legend() is None
        plt.close("all")

    def test_grayscale_preset_yields_black_edges(self, diagram_with_R):
        from matplotlib.patches import FancyArrowPatch
        renderer = DiagramRenderer(style=grayscale_style())
        ax = renderer.draw(diagram_with_R)
        for p in ax.patches:
            if isinstance(p, FancyArrowPatch):
                rgba = tuple(round(c, 3) for c in p.get_edgecolor())
                # Pure black RGBA = (0, 0, 0, 1)
                assert rgba[:3] == (0.0, 0.0, 0.0)
        plt.close("all")

    def test_draw_all_does_not_call_show(self, two_external_diagram):
        renderer = DiagramRenderer()
        with patch.object(plt, "show") as mock_show:
            fig = renderer.draw_all(
                [two_external_diagram, two_external_diagram], ncols=2,
            )
        assert mock_show.call_count == 0
        # Returned figure has expected number of axes
        assert len(fig.axes) >= 2
        assert fig._suptitle is None
        assert len(fig.legends) == 1
        assert all(ax.get_legend() is None for ax in fig.axes)
        plt.close("all")

    def test_draw_all_uses_upper_right_empty_panel_for_shared_legend(
        self, two_external_diagram,
    ):
        renderer = DiagramRenderer()
        fig = renderer.draw_all(
            [two_external_diagram, two_external_diagram, two_external_diagram],
            ncols=2,
        )

        assert len(fig.legends) == 0
        assert fig.axes[1].get_legend() is not None
        assert fig.axes[1].get_title() == ""
        assert not fig.axes[1].lines
        assert not fig.axes[1].patches
        plt.close("all")

    def test_draw_all_can_use_per_panel_legends(self, two_external_diagram):
        renderer = DiagramRenderer()
        fig = renderer.draw_all([two_external_diagram], shared_legend=False)
        assert len(fig.legends) == 0
        assert fig.axes[0].get_legend() is not None
        plt.close("all")

    def test_draw_all_compact_rows_do_not_overlap(self):
        reset_uid_counter()
        x_field = Field("X", "physical", n_components=3)
        psi = Field("psi", "response", n_components=3)
        action = Action(vertices=[
            Vertex(fields=[psi, x_field, x_field], coupling="F"),
            Vertex(fields=[psi, psi, psi], coupling="K", local=False),
        ])
        result = compute_moment(
            [x_field("a", "x"), x_field("b", "y"), x_field("c", "z")],
            action,
            order=1,
            response_phase=True,
        )

        fig = result.draw_diagrams(order=1, figsize=(3.8, 3.0), ncols=4)
        assert fig is not None
        assert len(fig.legends) == 0
        assert fig.axes[3].get_legend() is not None
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        active_axes = [
            ax for ax in fig.axes
            if ax.get_title() or ax.lines or ax.patches or ax.texts
        ]
        rows: dict[float, list] = {}
        for ax in active_axes:
            rows.setdefault(round(ax.get_position().y0, 4), []).append(
                ax.get_tightbbox(renderer),
            )
        row_bounds = [
            (row_y, min(b.y0 for b in boxes), max(b.y1 for b in boxes))
            for row_y, boxes in rows.items()
        ]
        row_bounds.sort(key=lambda item: item[0], reverse=True)

        for upper, lower in zip(row_bounds, row_bounds[1:]):
            assert upper[1] - lower[2] >= 8.0
        assert max(b[2] for b in row_bounds) <= fig.bbox.y1
        plt.close("all")

    @pytest.mark.parametrize("pinned", [False, True])
    def test_tadpole_is_inside_the_axes(self, pinned):
        phi = Field("phi", "physical")
        psi = Field("psi", "response")
        action = Action([Vertex(fields=[phi, phi, psi], coupling="F")])
        result = compute_moment([phi("x")], action, order=1)
        diagram = result.diagrams_by_order[1][0].to_feynman_diagram()
        positions = None
        if pinned:
            positions = {diagram.external_nodes[0]: (0, 0), diagram.vertex_nodes[0]: (2, 0)}
        ax = DiagramRenderer().draw(diagram, positions=positions, show_legend=False)
        try:
            ax.figure.canvas.draw()
            loop, = [p for p in ax.patches if isinstance(p, plt.Circle)]
            bounds = loop.get_window_extent(ax.figure.canvas.get_renderer())
            assert ax.bbox.x0 < bounds.x0 < bounds.x1 < ax.bbox.x1
            assert ax.bbox.y0 < bounds.y0 < bounds.y1 < ax.bbox.y1
        finally:
            plt.close(ax.figure)

    def test_interaction_diagrams_are_not_flat_compressed(self):
        reset_uid_counter()
        x_field = Field("X", "physical", n_components=3)
        psi = Field("psi", "response", n_components=3)
        action = Action(vertices=[
            Vertex(fields=[psi, x_field, x_field], coupling="F"),
        ])
        result = compute_moment(
            [x_field("a", "x"), x_field("b", "y")],
            action,
            order=2,
            response_phase=True,
        )

        fig = result.draw_diagrams(order=2)
        assert fig is not None
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        for ax in fig.axes:
            if not ax.get_title():
                continue
            y0, y1 = ax.get_ylim()
            assert y1 - y0 > 4.0
            for artist in [*ax.lines, *ax.patches]:
                bbox = artist.get_window_extent(renderer)
                assert bbox.y0 >= ax.bbox.y0 - 1.0
                assert bbox.y1 <= ax.bbox.y1 + 1.0
        plt.close("all")

    def test_draw_all_show_true_calls_show(self, two_external_diagram):
        renderer = DiagramRenderer()
        with patch.object(plt, "show") as mock_show:
            renderer.draw_all([two_external_diagram], show=True)
        assert mock_show.call_count == 1
        plt.close("all")

    def test_result_draw_diagrams_returns_figure(self):
        reset_uid_counter()
        phi = Field("phi", "physical")
        psi = Field("psi", "response")
        action = Action(vertices=[Vertex(fields=[phi, psi], coupling="g")])
        result = compute_moment([phi("x"), phi("y")], action, order=1)

        with patch.object(plt, "show") as mock_show:
            fig = result.draw_diagrams(order=1, show=True, ncols=1)

        assert fig is not None
        assert len(fig.axes) >= 1
        assert mock_show.call_count == 1
        plt.close("all")

    def test_disconnected_components_are_separated(self):
        fd = FeynmanDiagram()
        e0 = fd.add_external_point("a", "physical", spatial="x")
        v0 = fd.add_vertex("F")
        e1 = fd.add_external_point("b", "physical", spatial="y")
        v1 = fd.add_vertex("F")
        fd.add_propagator(e0, v0, "R", phi_end=e0, psi_end=v0)
        fd.add_propagator(e1, v1, "R", phi_end=e1, psi_end=v1)

        pos = compute_layout(fd)
        left = [pos[e0][0], pos[v0][0]]
        right = [pos[e1][0], pos[v1][0]]
        gap = min(right) - max(left)
        assert gap >= 0.9

    def test_legacy_PROP_STYLES_override(self, two_external_diagram):
        from matplotlib.patches import FancyArrowPatch
        original = dict(DiagramRenderer.PROP_STYLES["C"])
        try:
            DiagramRenderer.PROP_STYLES["C"] = {
                "linestyle": "-", "color": "#00ff00", "linewidth": 3.0,
            }
            ax = DiagramRenderer().draw(two_external_diagram)
            target = (0.0, 1.0, 0.0, 1.0)
            edges = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
            colors = {tuple(round(c, 3) for c in e.get_edgecolor()) for e in edges}
            assert any(
                all(abs(a - b) < 0.01 for a, b in zip(c, target)) for c in colors
            ), f"expected lime green via legacy PROP_STYLES, got {colors}"
        finally:
            DiagramRenderer.PROP_STYLES["C"] = original
            plt.close("all")

    def test_publication_rcparams_do_not_leak(self, two_external_diagram):
        before = matplotlib.rcParams["font.family"]
        renderer = DiagramRenderer(style=publication_style())
        renderer.draw(two_external_diagram)
        after = matplotlib.rcParams["font.family"]
        assert before == after
        plt.close("all")

    def test_empty_diagram_produces_axes(self):
        fd = FeynmanDiagram()
        ax = DiagramRenderer().draw(fd, title="empty")
        assert ax.get_title() == "empty"
        plt.close("all")


class TestRPropagatorArrowDirection:
    """The R propagator is directed: the arrow must point from the
    response (ψ) end to the physical (φ) end — the arrowhead lands on
    ``phi_end``.  This locks the convention shared with the TikZ
    renderer (drawing_tikz.py: "arrow points psi → phi") and guards
    against the historical bug where the matplotlib renderer drew φ → ψ.

    The head is steered onto ``phi_end`` via the arrowstyle (``"<|-"``
    head on posA, ``"-|>"`` head on posB) rather than by swapping
    posA/posB — swapping would flip the curvature side and make
    parallel edges overlap (see ``test_parallel_..._do_not_overlap``).
    """

    @staticmethod
    def _r_arrowhead_xy(phi_x: float, psi_x: float):
        """Render one R edge with φ/ψ ends pinned and return the
        coordinates of the arrowHEAD (resolved from the arrowstyle)."""
        from matplotlib.patches import FancyArrowPatch

        fd = FeynmanDiagram()
        e0 = fd.add_external_point("a", "physical", spatial="x")
        v = fd.add_vertex("F")
        fd.add_propagator(e0, v, kind="R", phi_end=e0, psi_end=v)

        pos = {e0: (phi_x, 0.0), v: (psi_x, 0.0)}
        ax = DiagramRenderer().draw(fd, positions=pos)
        arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
        assert len(arrows) == 1, "expected exactly one R edge"
        arr = arrows[0]
        posA, posB = arr._posA_posB
        # "<|-" → CurveFilledA (head on posA); "-|>" → CurveFilledB (posB).
        head = posA if type(arr.get_arrowstyle()).__name__.endswith("A") else posB
        plt.close("all")
        return head

    def test_arrowhead_lands_on_phi_end(self):
        # φ end at x=0, ψ end at x=2 → head must land near x=0 (φ).
        head = self._r_arrowhead_xy(phi_x=0.0, psi_x=2.0)
        assert abs(head[0] - 0.0) < abs(head[0] - 2.0), (
            f"R arrowhead should point to the φ end (x=0), got {head}"
        )

    def test_arrowhead_follows_phi_end_when_swapped(self):
        # Swap the geometry: φ end at x=2, ψ end at x=0 → head near x=2.
        head = self._r_arrowhead_xy(phi_x=2.0, psi_x=0.0)
        assert abs(head[0] - 2.0) < abs(head[0] - 0.0), (
            f"R arrowhead should follow the φ end (x=2), got {head}"
        )

    def test_parallel_C_and_R_edges_do_not_overlap(self):
        """A C edge and an R edge between the same node pair must bow to
        opposite sides.  That requires (a) an identical posA→posB
        orientation for both and (b) opposite-sign curvature, so they
        fan apart.  Reversing the R edge's orientation to steer its head
        (the historical regression) breaks (a) and the two coincide.
        """
        from matplotlib.patches import FancyArrowPatch

        fd = FeynmanDiagram()
        v1 = fd.add_vertex("F")
        v2 = fd.add_vertex("F")
        # Two parallel propagators between the same vertex pair (as in
        # the order-2 2-point diagrams #4/#6: one C, one R).
        fd.add_propagator(v1, v2, kind="C")
        fd.add_propagator(v1, v2, kind="R", phi_end=v1, psi_end=v2)

        pos = {v1: (0.0, 0.0), v2: (2.0, 0.0)}
        ax = DiagramRenderer().draw(fd, positions=pos)
        arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
        assert len(arrows) == 2, "expected one C edge and one R edge"

        starts = {
            (round(float(a._posA_posB[0][0]), 6), round(float(a._posA_posB[0][1]), 6))
            for a in arrows
        }
        rads = [a.get_connectionstyle().rad for a in arrows]
        assert len(starts) == 1, (
            "parallel edges drawn with inconsistent orientation — they "
            f"will bow onto the same side; got starts={starts}"
        )
        assert rads[0] == pytest.approx(-rads[1]) and rads[0] != 0.0, (
            f"parallel edges should curve to opposite sides; got rads={rads}"
        )
        plt.close("all")

    def test_parallel_edge_curvature_is_configurable(self):
        """``LayoutParams.parallel_edge_curvature`` controls the bow of a
        parallel-edge bundle: a 2-edge bundle should render with
        ``rad = ±0.5 × curvature``."""
        from matplotlib.patches import FancyArrowPatch

        fd = FeynmanDiagram()
        v1 = fd.add_vertex("F")
        v2 = fd.add_vertex("F")
        fd.add_propagator(v1, v2, kind="C")
        fd.add_propagator(v1, v2, kind="R", phi_end=v1, psi_end=v2)
        pos = {v1: (0.0, 0.0), v2: (2.0, 0.0)}

        for curv in (0.35, 0.6, 1.0):
            style = dataclasses.replace(
                default_style(),
                layout=dataclasses.replace(
                    default_style().layout, parallel_edge_curvature=curv
                ),
            )
            ax = DiagramRenderer(style=style).draw(fd, positions=pos)
            arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
            mags = sorted(abs(a.get_connectionstyle().rad) for a in arrows)
            assert mags == pytest.approx([0.5 * curv, 0.5 * curv]), (
                f"curvature={curv}: expected |rad|=0.5×curv, got {mags}"
            )
            plt.close("all")
