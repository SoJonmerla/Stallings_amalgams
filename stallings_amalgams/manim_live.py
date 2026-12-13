"""
manim_live.py

Event-driven animation of Stallings graph construction.

The scene runs a *generator* that yields operations; the engine
animates each operation as it happens.

Design
------
Positions for vertices added during the animation are chosen incrementally, 
one edge-length away from the parent, 
in a direction chosen to avoid existing neighbours. 
The initial layout is computed with Kamada-Kawai; subsequent additions 
use the incremental rule.

"""

from __future__ import annotations

from typing import Iterator, Any

import numpy as np
from manim import (
    Scene, VGroup, Dot, Text, Arrow, CurvedArrow, Line, Arc, CubicBezier, smooth,
    FadeIn, Transform, FadeOut, Create, GrowFromPoint, AnimationGroup, MoveAlongPath, interpolate_color,
    MovingCameraScene, YELLOW, WHITE, GREY, GREEN, ORANGE, ORIGIN,
)
import networkx as nx
from stallings_amalgams import Graph


# ---------------------------------------------------------------------------
# Layout: incremental, deterministic, no global solve
# ---------------------------------------------------------------------------

class IncrementalLayout:
    """
    Keeps a position for every vertex, updated as vertices are added.

    The basepoint sits at the origin.  A new vertex attached to a
    parent ``p`` is placed at ``pos[p] + edge_length * (cos θ, sin θ)``,
    where θ is chosen to sit in the middle of the largest angular gap
    between existing neighbours of ``p``.

    When vertices are glued, the positions of the removed vertices
    are dropped and the surviving vertex keeps its position (or moves
    to the midpoint if the caller requests it).
    """

    def __init__(self, edge_length: float = 1.0):
        self.edge_length = edge_length
        self.positions: dict[int, np.ndarray] = {}
        self._neighbour_angles: dict[int, list[float]] = {}

    # -- queries ---------------------------------------------------------
    def get(self, v: int) -> np.ndarray:
        return self.positions[v]

    def has(self, v: int) -> bool:
        return v in self.positions

    # -- mutation --------------------------------------------------------
    def init_vertex(self, v: int, position: np.ndarray | None = None) -> None:
        if position is None:
            position = np.zeros(3)
        self.positions[v] = np.array(position, dtype=float)

    def place_new(self, v: int, parent: int) -> np.ndarray:
        """Choose a position for v as a neighbour of parent."""
        p = self.positions[parent]
        theta = self._choose_angle(parent)
        offset = self.edge_length * np.array([np.cos(theta), np.sin(theta), 0.0])
        self.positions[v] = p + offset
        self._neighbour_angles.setdefault(parent, []).append(theta)
        self._neighbour_angles.setdefault(v, []).append((theta + np.pi) % (2 * np.pi))

        return self.positions[v]

    def _choose_angle(self, parent: int) -> float:
        used = sorted(self._neighbour_angles.get(parent, []))
        if not used:
            return 0.0
        if len(used) == 1:
            return (used[0] + np.pi) % (2 * np.pi)
        # largest gap between consecutive angles (mod 2π)
        gaps = []
        for i, a in enumerate(used):
            b = used[(i + 1) % len(used)]
            diff = (b - a) % (2 * np.pi)
            gaps.append((diff, i))
        _, i = max(gaps)
        a = used[i]
        b = used[(i + 1) % len(used)]
        diff = (b - a) % (2 * np.pi)
        return (a + diff / 2) % (2 * np.pi)

    def merge(self, keep: int, drop: int, at: np.ndarray | None = None) -> None:
        """
        Remove drop from the layout.
        
        Neighbour-angle caches are invalidated rather than combined because
        the merge changes positions and incidence.
        """
        if at is not None:
            self.positions[keep] = np.array(at, dtype=float)

        self.positions.pop(drop, None)
        self._neighbour_angles.pop(keep, None)
        self._neighbour_angles.pop(drop, None)

    def renumber_after_removal(self, removed: int) -> None:
        """After glue removes index ``removed``, shift positions > removed down by 1."""
        new_positions = {}
        for v, p in self.positions.items():
            if v == removed:
                continue
            new_positions[v - 1 if v > removed else v] = p
        self.positions = new_positions

        new_slots = {}
        for v, slots in self._neighbour_angles.items():
            if v == removed:
                continue
            new_slots[v - 1 if v > removed else v] = slots
        self._neighbour_angles = new_slots

    def clear_neighbour_angles(self, vertices: set[int] | None = None) -> None:
        """
        Clear cached neighbour directions.

        If vertices is None, clear the entire cache.
        """
        if vertices is None:
            self._neighbour_angles.clear()
            return

        for vertex in vertices:
            self._neighbour_angles.pop(vertex, None)


    def set_neighbour_angles(
        self,
        vertex: int,
        angles: list[float],
    ) -> None:
        self._neighbour_angles[vertex] = angles


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------

class LiveGraphEngine:
    """
    Animates operations on a Graph.

    Usage from a Scene::

        engine = LiveGraphEngine(self, G)
        engine.install()
        ...
        engine.add_edge(0, -1, "a")
        engine.glue([1, 2])
    """

    def __init__(
        self,
        scene: Scene,
        graph: Graph,
        *,
        edge_length: float = 1.0,
        vertex_radius: float = 0.06,
        arrow_tip: float = 0.12,
        run_time: float = 0.5,
        label_policy: str = "basepoint",   # "all" | "basepoint" | "none"
        font_size: int = 16,
        edge_color=GREY,
        grow_color=GREEN,
        fold_color=ORANGE,
        phase_hold_time: float = 1.8,
        phase_fade_time: float = 0.25,
        fold_rotate_time_factor: float = 4,
    ):
        self.scene = scene
        self.graph = graph
        self.layout = IncrementalLayout(edge_length=edge_length)
        self.edge_length = edge_length
        self.vertex_radius = vertex_radius
        self.arrow_tip = arrow_tip
        self.run_time = run_time
        self.label_policy = label_policy
        self.font_size = font_size
        self.edge_color = edge_color
        self.grow_color = grow_color
        self.fold_color = fold_color
        self.phase_hold_time = phase_hold_time
        self.phase_fade_time = phase_fade_time
        self.fold_rotate_time_factor = fold_rotate_time_factor
        self._pending_wedge = None
        self._pending_glue = None

        self.dots: dict[int, Dot] = {}
        self.labels: dict[int, Text] = {}
        self.edges: dict[tuple, Any] = {}
        # Curvature currently assigned to each visible edge.
        self.edge_curvatures: dict[tuple, float] = {}
        # basepoint at origin
        self.layout.init_vertex(graph.basepoint)

    # -- installation ----------------------------------------------------

    def install(self) -> None:
        """Draw the current graph without animation, using Kamada–Kawai layout."""
        self._layout_with_kk()
        self.graph.observer = self

        vgroup = VGroup()
        for v in range(self.graph.n_verts):
            dot, lbl = self._make_vertex(v)
            self.dots[v] = dot
            vgroup.add(dot)
            if lbl is not None:
                self.labels[v] = lbl
                vgroup.add(lbl)

        curvatures = self._compute_edge_curvatures()
        for label in self.graph.mat:
            if label.endswith("^-1"):
                continue
            for u, v in np.argwhere(self.graph.mat[label]):
                u, v = int(u), int(v)
                key = (u, v, label)
                rad = curvatures.get(key, 0.0)

                edge = self._all_make_edge(
                    self.layout.get(u),
                    self.layout.get(v),
                    label,
                    rad=rad,
                )

                if edge is not None:
                    self.edges[key] = edge
                    self.edge_curvatures[key] = rad
                    vgroup.add(edge)
        self._refresh_neighbour_angles(
            set(range(self.graph.n_verts))
        )

        self.scene.add(vgroup)


    def _layout_with_kk(self) -> None:
        """Lay out every vertex with Kamada-Kawai, rescaled to edge_length units."""
        nx_graph =self.graph.to_networkx()
        if nx_graph.number_of_nodes() == 0:
            return
        if nx_graph.number_of_nodes() == 1:
            v = next(iter(nx_graph.nodes))
            self.layout.positions[v] = np.zeros(3)
            return

        raw = nx.kamada_kawai_layout(nx_graph)

        # KK normalises to roughly [-1, 1].  Rescale so the *median* edge
        # length matches self.edge_length — that keeps the layout in the
        # same coordinate scale as the angle-slot placements that follow.
        edge_lengths = [
            np.linalg.norm(np.array(raw[u]) - np.array(raw[v]))
            for u, v in nx_graph.edges()
        ]
        median_len = float(np.median(edge_lengths)) if edge_lengths else 1.0
        scale = self.edge_length / median_len if median_len > 1e-9 else 1.0

        for v in range(self.graph.n_verts):
            if v in raw:
                p = raw[v]
                self.layout.positions[v] = np.array([p[0] * scale, p[1] * scale, 0.0])
            else:
                # Unreachable from the basepoint; place at origin as a fallback.
                self.layout.positions[v] = np.zeros(3)

    def _free_component_position(self) -> np.ndarray:
        """
        Find a position for a new disconnected component,
        to the right of the existing graph.
        """
        if not self.layout.positions:
            return np.zeros(3)

        points = np.array(list(self.layout.positions.values()))

        rightmost = np.max(points[:, 0])
        centre_y = np.mean(points[:, 1])

        return np.array([
            rightmost + 2.0 * self.edge_length,
            centre_y,
            0.0,
        ])

    def _grow_edge_with_vertex(
        self,
        u: int,
        v: int,
        label: str,
        *,
        moving_vertex: int,
    ) -> None:
        """
        Animate a newly created edge together with its moving endpoint.
        """

        fixed_vertex = v if moving_vertex == u else u

        target = self.layout.get(moving_vertex).copy()
        start = self.dots[fixed_vertex].get_center().copy()

        moving_dot = self.dots[moving_vertex]

        # Initially place the new vertex at the existing vertex.
        moving_dot.move_to(start)

        if moving_vertex in self.labels:
            moving_label = self.labels[moving_vertex]
            label_offset = moving_label.get_center() - target
            moving_label.move_to(start + label_offset)
        else:
            moving_label = None

        self.scene.add(moving_dot)

        if moving_label is not None:
            self.scene.add(moving_label)

        key = (u, v, label)

        rad = 0.0

        edge = self._all_make_edge(
            self.dots[u].get_center(),
            self.dots[v].get_center(),
            label,
            rad=rad,
            allow_loop=False,
        )

        if edge is None:
            return

        edge.set_color(self.grow_color)

        def update_edge(mob):
            p_u = self.dots[u].get_center()
            p_v = self.dots[v].get_center()

            new_edge = self._all_make_edge(
                p_u,
                p_v,
                label,
                rad=rad,
                allow_loop=False,
            )
            new_edge.set_color(mob.get_color())
            mob.become(new_edge)

        edge.add_updater(update_edge)

        self.edges[key] = edge
        self.edge_curvatures[key] = rad

        self.scene.add(edge)

        animations = [
            moving_dot.animate.move_to(target),
        ]

        if moving_label is not None:
            animations.append(
                moving_label.animate.move_to(
                    target + label_offset
                )
            )

        self.scene.play(
            *animations,
            run_time=self.run_time,
            rate_func=smooth,
        )

        edge.remove_updater(update_edge)

        # Restore the canonical final edge geometry.
        final_edge = self._all_make_edge(
            self.dots[u].get_center(),
            self.dots[v].get_center(),
            label,
            rad=rad,
        )

        edge.become(final_edge)

        self._temporary_edge_color(
            edge,
            self.grow_color,
        )

    def before_add_edge(
        self,
        u: int,
        v: int,
        label: str,
    ) -> None:
        """
        Called before the graph adds an edge.  The engine can animate
        the preparations for the addition of the edge if we want.
        """
        pass


    def after_add_edge(
        self,
        u: int,
        v: int,
        label: str,
        new_vertices: tuple[int, ...],
    ) -> None:
        """
        Animate an edge addition.

        If new vertices are created, animate the edge growing
        while the new terminal vertex follows its endpoint.
        """

        # Normalize inverse labels to the displayed orientation.
        if label.endswith("^-1"):
            label = label[:-3]
            u, v = v, u

        key = (u, v, label)

        if key in self.edges:
            return

        new = set(new_vertices)

        # --------------------------------------------------
        # Case 1: both vertices already exist
        # --------------------------------------------------
        if not new:

            rad = self._best_curvature(u, v, label)

            edge = self._all_make_edge(
                self.layout.get(u),
                self.layout.get(v),
                label,
                rad=rad,
            )

            if edge is None:
                return

            self.edges[key] = edge
            self.edge_curvatures[key] = rad

            edge.set_color(self.grow_color)

            self.scene.play(
                Create(edge),
                run_time=self.run_time,
            )

            self._temporary_edge_color(
                edge,
                self.grow_color,
            )

        # --------------------------------------------------
        # Case 2: exactly one new vertex
        # --------------------------------------------------
        elif len(new) == 1:

            new_vertex = next(iter(new))
            parent = v if new_vertex == u else u

            # Choose the final position.
            self.layout.place_new(new_vertex, parent)

            dot, lbl = self._make_vertex(new_vertex)

            self.dots[new_vertex] = dot

            if lbl is not None:
                self.labels[new_vertex] = lbl

            # _grow_edge_with_vertex will position and animate
            # the new dot and its label.

            self._grow_edge_with_vertex(
                u,
                v,
                label,
                moving_vertex=new_vertex,
            )

        # --------------------------------------------------
        # Case 3: both vertices are new
        # --------------------------------------------------
        else:

            # Place the initial vertex in a free region.
            initial_position = self._free_component_position()

            self.layout.init_vertex(
                u,
                initial_position,
            )

            dot_u, lbl_u = self._make_vertex(u)

            self.dots[u] = dot_u

            anims = [FadeIn(dot_u)]

            if lbl_u is not None:
                self.labels[u] = lbl_u
                anims.append(FadeIn(lbl_u))

            self.scene.play(
                *anims,
                run_time=self.run_time / 2,
            )

            # Place the terminal vertex relative to u.
            self.layout.place_new(v, u)

            dot_v, lbl_v = self._make_vertex(v)

            self.dots[v] = dot_v

            self.scene.add(dot_v)

            if lbl_v is not None:
                self.labels[v] = lbl_v
                self.scene.add(lbl_v)

            self._grow_edge_with_vertex(
                u,
                v,
                label,
                moving_vertex=v,
            )

        self._refresh_neighbour_angles({u, v})


    def before_Wedge(
        self,
        other: Graph,
        vertex: int,
        other_vertex: int,
        vertex_map: dict[int, int],
    ) -> None:
        """
        Prepare the animation of a wedge operation.
        """

        self._pending_wedge = {
            "n1": self.graph.n_verts,
            "vertex": vertex,
            "other_vertex": other_vertex,
            "vertex_map": vertex_map,
        }

    # def _rebuild_angle_slots(self) -> None:
    #     """
    #     Rebuild the angle-slot bookkeeping from the *current* positions
    #     and edge set.  Called after install and after any glue, so that
    #     later ``place_new`` calls know which directions are already taken
    #     at each vertex.
    #     """
    #     self.layout._angle_slots = {}
    #     for label in self.graph.mat:
    #         if label.endswith("^-1"):
    #             continue
    #         for u, v in np.argwhere(self.graph.mat[label]):
    #             u, v = int(u), int(v)
    #             if u == v:
    #                 continue
    #             d = self.layout.positions[v] - self.layout.positions[u]
    #             if np.linalg.norm(d[:2]) < 1e-9:
    #                 continue
    #             self.layout._angle_slots.setdefault(u, []).append(
    #                 float(np.arctan2(d[1], d[0]))
    #             )

    
    def _refresh_neighbour_angles(
        self,
        vertices: set[int],
    ) -> None:
        """
        Recompute chord directions used for incremental vertex placement
        only at the specified vertices.

        Curvature does not affect these directions. Parallel edges between
        the same two vertices occupy the same neighbour direction, so their
        angle is stored only once.
        """
        for vertex in vertices:
            if not self.layout.has(vertex):
                continue

            p_vertex = self.layout.get(vertex)
            angles: list[float] = []
            seen_neighbours: set[int] = set()

            for u, v, _ in self._incident_edge_keys(vertex):
                if u == v:
                    # A loop does not point towards a distinct neighbouring
                    # vertex, so it does not reserve a placement direction.
                    continue

                neighbour = v if u == vertex else u

                if neighbour in seen_neighbours:
                    continue

                if not self.layout.has(neighbour):
                    continue

                delta = self.layout.get(neighbour) - p_vertex

                if np.linalg.norm(delta[:2]) < 1e-9:
                    continue

                angles.append(
                    float(np.arctan2(delta[1], delta[0]))
                    % (2 * np.pi)
                )
                seen_neighbours.add(neighbour)

            self.layout.set_neighbour_angles(vertex, angles)
    
    
    def _incident_edge_keys(self, vertex: int) -> set:
        """Return every displayed edge incident to vertex."""
        return {
            key
            for key in self.edges
            if key[0] == vertex or key[1] == vertex
        }

    def _compute_edge_curvatures(
        self,
        angle_tolerance: float = 0.20,     # ~11 degrees
        curve_step: float = 0.18,          # Manim "rad" per offset unit
    ) -> dict[tuple, float]:
        """
        Return { (u, v, label): rad } for every positive-label edge.

        rad = 0.0 means "draw straight".  Non-zero means "curve with this
        Manim arc3 rad".

        Two sources of overlap are handled:

        * Multiple outgoing edges at the same vertex pointing in
        nearly the same direction.
        * Bidirectional pairs (u -> v and v -> u present).
        """
        result: dict[tuple, float] = {}

        # ----- bidirectional pairs ---------------------------------------
        # Mark these first; a bidirectional pair is curved to opposite sides.
        bidirectional: set[tuple] = set()
        for label in self.graph.mat:
            if label.endswith("^-1"):
                continue
            for u, v in np.argwhere(self.graph.mat[label]):
                u, v = int(u), int(v)
                if u == v:
                    continue
                # Check whether the opposite direction exists for the
                # same underlying label pair (any label whose inverse is
                # present will have been recorded in self.graph.mat).
                if self.graph.mat[label][v, u]:
                    bidirectional.add((u, v, label))

        # ----- outgoing-angle groups -------------------------------------
        for u in range(self.graph.n_verts):
            outgoing: list[tuple[float, int, str]] = []
            for label in self.graph.mat:
                if label.endswith("^-1"):
                    continue
                for v_arr in np.nonzero(self.graph.mat[label][u])[0]:
                    v = int(v_arr)
                    if u == v:
                        continue
                    d = self.layout.positions[v] - self.layout.positions[u]
                    if np.linalg.norm(d[:2]) < 1e-9:
                        continue
                    outgoing.append((float(np.arctan2(d[1], d[0])), v, label))

            outgoing.sort(key=lambda t: t[0])

            # Greedy clustering by angular proximity.
            group: list[tuple[float, int, str]] = []
            groups: list[list[tuple[float, int, str]]] = []
            for item in outgoing:
                if group and item[0] - group[-1][0] > angle_tolerance:
                    groups.append(group)
                    group = []
                group.append(item)
            if group:
                groups.append(group)

            for g in groups:
                n = len(g)
                if n == 1:
                    angle, v, label = g[0]
                    # A single edge: straight unless it's part of a
                    # bidirectional pair, in which case curve it.
                    if (u, v, label) in bidirectional:
                        result[(u, v, label)] = curve_step * 0.5
                    else:
                        result[(u, v, label)] = 0.0
                else:
                    # n edges share a direction: fan them out.
                    for i, (angle, v, label) in enumerate(g):
                        offset = i - (n - 1) / 2.0
                        rad = curve_step * offset
                        # If the edge is also bidirectional, add a small
                        # bias so it doesn't sit exactly on top of its
                        # reverse.
                        if (u, v, label) in bidirectional:
                            rad += curve_step * 0.5
                        result[(u, v, label)] = rad

        return result

    # -- vertex and edge factories ---------------------------------------

    def _make_vertex(self, v: int) -> tuple[Dot, Text | None]:
        p = self.layout.get(v)
        colour = YELLOW if v == self.graph.basepoint else WHITE
        dot = Dot(point=p, radius=self.vertex_radius, color=colour)

        lbl = None
        if self.label_policy == "all" or (
            self.label_policy == "basepoint" and v == self.graph.basepoint
        ):
            try:
                lbl = Text(str(v), font_size=self.font_size, color=colour)
                radial = p[:2].copy()
                norm = np.linalg.norm(radial)
                offset = (
                    radial / norm * (self.vertex_radius + 0.12)
                    if norm > 1e-6
                    else np.array([0.0, self.vertex_radius + 0.12])
                )
                lbl.move_to(p + np.concatenate((offset, [0.0])))
            except Exception:
                # On some Windows setups, Text can fail due to native
                # font/SVG dependencies. Skip labels so graph animation
                # still renders.
                lbl = None
        return dot, lbl

    # def _make_edge(
    #     self, u: int, v: int, label: str, *, rad: float = 0.0
    # ):
    #     p_u = self.layout.get(u)
    #     p_v = self.layout.get(v)

    #     if u == v:
    #         return self._loop_from_center(
    #             p_u,
    #             self.edge_color,
    #             direction=np.array([1.0, 0.0, 0.0]),
    #             side=1.0,
    #         )


    #     d = p_v - p_u
    #     length = np.linalg.norm(d[:2])
    #     if length < 1e-9:
    #         return None
    #     dir_ = d / length
    #     # start = p_u + dir_ * self.vertex_radius
    #     # end = p_v - dir_ * self.vertex_radius
    #     start = p_u.copy()
    #     end = p_v.copy()

    #     if abs(rad) < 1e-6:
    #         return Arrow(
    #             start, end, buff=0,
    #             tip_length=self.arrow_tip, color=self.edge_color, stroke_width=2,
    #         )
    #     return CurvedArrow(
    #         start, end, angle=rad,
    #         tip_length=self.arrow_tip, color=self.edge_color, stroke_width=2,
    #     )


    def _all_make_edge(
        self,
        p_u: np.ndarray,
        p_v: np.ndarray,
        label: str,
        *,
        rad: float = 0.0,
        initial_direction: np.ndarray | None = None,
        allow_loop: bool = True,
        loop_start_ratio: float = 0.75,
    ):
        """
        Construct an edge as a single cubic Bezier curve.

        Curvature depends on the current endpoint distance relative to
        self.edge_length.

        Parameters
        ----------
        p_u, p_v : np.ndarray
            Current positions of the endpoints.

        label : str
            Label for the edge.


        rad : float
            Signed curvature parameter for ordinary edges.

        initial_direction : np.ndarray, optional
            Original edge direction. Used to preserve orientation when
            the endpoints approach each other.

        allow_loop : bool, default=True
            Whether additional loop curvature is allowed to develop.
            Set to False when animating the growth of a new edge.

        loop_start_ratio : float, default=0.75
            Fraction of self.edge_length below which additional
            loop curvature begins developing.
        """

        p_u = np.array(p_u, dtype=float)
        p_v = np.array(p_v, dtype=float)

        chord = p_v - p_u
        current_length = float(np.linalg.norm(chord[:2]))

        # --------------------------------------------------
        # 1. Determine the edge direction
        # --------------------------------------------------

        if initial_direction is None:
            initial_direction = chord.copy()

        direction = np.array(initial_direction, dtype=float)
        direction[2] = 0.0

        direction_norm = float(np.linalg.norm(direction[:2]))

        if direction_norm < 1e-9:
            direction = np.array([1.0, 0.0, 0.0])
        else:
            direction /= direction_norm

        if current_length > 1e-5:
            current_direction = chord / current_length
        else:
            current_direction = direction

        # --------------------------------------------------
        # 2. Determine curvature orientation
        # --------------------------------------------------

        side = 1.0 if rad < 0.0 else -1.0

        normal = side * np.array([
            -current_direction[1],
            current_direction[0],
            0.0,
        ])
        normal_norm = float(np.linalg.norm(normal[:2]))
        
        normal /= normal_norm
        # final_normal = side * np.array([
        #     -direction[1],
        #     direction[0],
        #     0.0,
        # ])

        # --------------------------------------------------
        # 3. Determine loop progression
        # --------------------------------------------------

        if allow_loop:
            length_ratio = current_length / self.edge_length

            loop_progress = smooth(float(np.clip(
                (loop_start_ratio - length_ratio)
                / loop_start_ratio,
                0.0,
                1.0,
            )))
        else:
            loop_progress = 0.0

        # --------------------------------------------------
        # 4. Compute curvature
        # --------------------------------------------------

        original_bulge = (
            0.5
            * current_length
            * np.tan(abs(rad) / 2.0)
        )

        loop_radius = max(
            0.45 * self.edge_length,
            4.0 * self.vertex_radius,
        )

        final_control_height = (4.0 / 3.0) * loop_radius

        bulge = (
            (1.0 - loop_progress) * original_bulge
            + loop_progress * final_control_height
        )

        # --------------------------------------------------
        # 5. Compute Bezier control points
        # --------------------------------------------------

        start = p_u.copy()
        end = p_v.copy()

        side_spread = 0.35 * self.edge_length

        ordinary_chord_control = 0.35 * chord
        loop_chord_control = direction * side_spread

        control_1 = (
            start
            + (1.0 - loop_progress) * ordinary_chord_control
            - loop_progress * loop_chord_control
            + normal * bulge
        )

        control_2 = (
            end
            - (1.0 - loop_progress) * ordinary_chord_control
            + loop_progress * loop_chord_control
            + normal * bulge
        )

        # --------------------------------------------------
        # 6. Construct the curve
        # --------------------------------------------------

        return CubicBezier(
            start,
            control_1,
            control_2,
            end,
            color=self.edge_color,
            stroke_width=2,
        )


    # def _loop_from_center(
    #     self,
    #     center: np.ndarray,
    #     color,
    #     *,
    #     direction: np.ndarray | None = None,
    #     side: float = 1.0,
    # ):
    #     """
    #     Construct the canonical loop geometry used both during shrinking
    #     and after the graph operation has produced an actual self-loop.
    #     """
    #     center = np.array(center, dtype=float)

    #     if direction is None:
    #         direction = np.array([1.0, 0.0, 0.0])
    #     else:
    #         direction = np.array(direction, dtype=float)

    #     direction[2] = 0.0
    #     norm = float(np.linalg.norm(direction[:2]))

    #     if norm < 1e-9:
    #         direction = np.array([1.0, 0.0, 0.0])
    #     else:
    #         direction /= norm

    #     normal = side * np.array(
    #         [-direction[1], direction[0], 0.0]
    #     )
        
    #     # start = center + direction * self.vertex_radius
    #     # end = center - direction * self.vertex_radius

    #     # The loop starts and ends at the vertex centre.
    #     start = center.copy()
    #     end = center.copy()

    #     # For a cubic approximation to a semicircle, 4/3 is the standard
    #     # control-height factor relative to the radius.
    #     loop_radius = max(
    #         0.45 * self.edge_length,
    #         4.0 * self.vertex_radius,
    #     )
    #     control_height = (4.0 / 3.0) * loop_radius

    #     side_spread = 0.35 * self.edge_length

    #     control_1 = (
    #         start
    #         - direction * side_spread
    #         + normal * control_height
    #     )

    #     control_2 = (
    #         end
    #         + direction * side_spread
    #         + normal * control_height
    #     )

    #     loop = CubicBezier(
    #         start,
    #         control_1,
    #         control_2,
    #         end,
    #         color=color,
    #         stroke_width=2,
    #     )
    #     # loop.add_tip(tip_length=self.arrow_tip)

    #     return loop

    # def _edge_from_points(
    #     self,
    #     p_u: np.ndarray,
    #     p_v: np.ndarray,
    #     color,
    #     *,
    #     rad: float = 0.0,
    # ):
    #     """
    #     Temporary edge between arbitrary points, preserving curvature. Can completely replace with _shrinking_edge...
    #     """
    #     d = p_v - p_u
    #     length = float(np.linalg.norm(d[:2]))

    #     if length < 1e-6:
    #         return Line(
    #             p_u,
    #             p_u + np.array([1e-3, 0.0, 0.0]),
    #             color=color,
    #             stroke_width=2,
    #         )

    #     if length <= 2.0 * self.vertex_radius + 1e-6:
    #         return Line(
    #             p_u,
    #             p_v,
    #             color=color,
    #             stroke_width=2,
    #         )

    #     dir_ = d / length
    #     # start = p_u + dir_ * self.vertex_radius
    #     # end = p_v - dir_ * self.vertex_radius
    #     start = p_u.copy()
    #     end = p_v.copy()

    #     if abs(rad) < 1e-6:
    #         return Arrow(
    #             start,
    #             end,
    #             buff=0,
    #             tip_length=self.arrow_tip,
    #             color=color,
    #             stroke_width=2,
    #         )

    #     return CurvedArrow(
    #         start,
    #         end,
    #         angle=rad,
    #         tip_length=self.arrow_tip,
    #         color=color,
    #         stroke_width=2,
    #     )

    # def _shrinking_edge_from_points(
    #     self,
    #     p_u: np.ndarray,
    #     p_v: np.ndarray,
    #     color,
    #     *,
    #     rad: float,
    #     initial_length: float,
    #     initial_direction: np.ndarray,
    #     loop_start_ratio: float = 0.75,
    # ):
    #     """
    #     Construct an edge whose absolute curvature increases when its
    #     endpoint distance shrinks.

    #     This rule is independent of why the edge is shrinking. If its
    #     endpoint distance reaches zero, the edge becomes a loop.
    #     """
    #     p_u = np.array(p_u, dtype=float)
    #     p_v = np.array(p_v, dtype=float)

    #     chord = p_v - p_u
    #     current_length = float(np.linalg.norm(chord[:2]))

    #     direction = np.array(initial_direction, dtype=float)
    #     direction[2] = 0.0

    #     direction_norm = float(np.linalg.norm(direction[:2]))

    #     if direction_norm < 1e-9:
    #         direction = np.array([1.0, 0.0, 0.0])
    #     else:
    #         direction /= direction_norm

    #     # Keep the current chord orientation while it is numerically
    #     # meaningful. Near zero, retain the remembered orientation so
    #     # the curve cannot flip unpredictably.
    #     if current_length > 1e-5:
    #         current_direction = chord / current_length
    #     else:
    #         current_direction = direction

    #     # Select a stable side for the bulge. Preserve the sign of an
    #     # existing curvature; straight edges consistently bend left.
    #     side = 1.0 if rad < 0.0 else -1.0

    #     current_normal = side * np.array(
    #         [-current_direction[1], current_direction[0], 0.0]
    #     )

    #     final_normal = side * np.array(
    #         [-direction[1], direction[0], 0.0]
    #     )

    #     if initial_length < 1e-9:
    #         loop_progress = 1.0
    #     else:
    #         length_ratio = current_length / initial_length

    #         # No additional loop curvature while the edge remains at
    #         # least loop_start_ratio of its original length.
    #         loop_progress = np.clip(
    #             (loop_start_ratio - length_ratio) / loop_start_ratio,
    #             0.0,
    #             1.0,
    #         )

    #         # Smooth the transition so curvature does not suddenly start.
    #         loop_progress = smooth(float(loop_progress))

    #     # midpoint = 0.5 * (p_u + p_v)

    #     # # Ordinary trimmed endpoints.
    #     # if current_length > 2.0 * self.vertex_radius + 1e-6:
    #     #     ordinary_start = (
    #     #         p_u + current_direction * self.vertex_radius
    #     #     )
    #     #     ordinary_end = (
    #     #         p_v - current_direction * self.vertex_radius
    #     #     )
    #     # else:
    #     #     # Once the dots overlap, ordinary trimmed endpoints would
    #     #     # reverse order. Collapse them toward the midpoint instead.
    #     #     half_visible = max(
    #     #         0.5 * current_length - self.vertex_radius,
    #     #         0.0,
    #     #     )
    #     #     ordinary_start = (
    #     #         midpoint - current_direction * half_visible
    #     #     )
    #     #     ordinary_end = (
    #     #         midpoint + current_direction * half_visible
    #     #     )

    #     # # Final loop endpoints. At loop_progress == 1 these lie on
    #     # # opposite sides of the merged vertex.
    #     # loop_start = midpoint + direction * self.vertex_radius
    #     # loop_end = midpoint - direction * self.vertex_radius

    #     # start = (
    #     #     (1.0 - loop_progress) * ordinary_start
    #     #     + loop_progress * loop_start
    #     # )
    #     # end = (
    #     #     (1.0 - loop_progress) * ordinary_end
    #     #     + loop_progress * loop_end
    #     # )

    #     start = p_u.copy()
    #     end = p_v.copy()

    #     # Approximate the original CurvedArrow bulge. The important point
    #     # is that the final loop bulge is an absolute distance and
    #     # therefore does not collapse with the chord.
    #     original_bulge = (
    #         0.5
    #         * current_length
    #         * np.tan(abs(rad) / 2.0)
    #     )

    #     loop_radius = max(
    #         0.45 * self.edge_length,
    #         4.0 * self.vertex_radius,
    #     )
    #     final_control_height = (4.0 / 3.0) * loop_radius

    #     bulge = (
    #         (1.0 - loop_progress) * original_bulge
    #         + loop_progress * final_control_height
    #     )

    #     # Rotate the normal smoothly toward its stable final orientation.
    #     normal = (
    #         (1.0 - loop_progress) * current_normal
    #         + loop_progress * final_normal
    #     )

    #     normal_norm = float(np.linalg.norm(normal[:2]))

    #     if normal_norm < 1e-9:
    #         normal = final_normal
    #     else:
    #         normal /= normal_norm

    #     # When the edge is long, the controls follow the chord. When it
    #     # becomes a loop, they settle above the final loop endpoints.
    #     side_spread = 0.35 * self.edge_length
    #     ordinary_chord_control = 0.35 * (end - start)

    #     loop_chord_control = direction * side_spread

    #     control_1 = (
    #         start
    #         + (1.0 - loop_progress) * ordinary_chord_control
    #         - loop_progress * loop_chord_control
    #         + normal * bulge
    #     )

    #     control_2 = (
    #         end
    #         - (1.0 - loop_progress) * ordinary_chord_control
    #         + loop_progress * loop_chord_control
    #         + normal * bulge
    #     )

    #     curve = CubicBezier(
    #         start,
    #         control_1,
    #         control_2,
    #         end,
    #         color=color,
    #         stroke_width=2,
    #     )
    #     # curve.add_tip(tip_length=self.arrow_tip)

    #     return curve

    def _temporary_edge_color(
        self,
        edge,
        color,
        *,
        hold_time: float | None = None,
        fade_time: float | None = None,
    ) -> None:
        """
        Temporarily colour an edge without blocking the scene.

        The colour remains fixed for hold_time seconds and then fades to
        self.edge_color while subsequent Manim animations continue.
        """
        if edge is None:
            return

        if hold_time is None:
            hold_time = self.phase_hold_time

        if fade_time is None:
            fade_time = self.phase_fade_time

        # If this edge already has one of our colour updaters, remove it.
        # This allows an orange fold highlight to replace an unfinished
        # green growth highlight cleanly.
        previous_updater = getattr(edge, "_phase_color_updater", None)

        if previous_updater is not None:
            edge.remove_updater(previous_updater)

        elapsed = 0.0
        edge.set_color(color)

        def color_updater(mob, dt):
            nonlocal elapsed
            elapsed += dt

            if elapsed <= hold_time:
                mob.set_color(color)
                return

            if fade_time <= 0:
                alpha = 1.0
            else:
                alpha = min(
                    (elapsed - hold_time) / fade_time,
                    1.0,
                )

            mob.set_color(
                interpolate_color(
                    color,
                    self.edge_color,
                    alpha,
                )
            )

            if alpha >= 1.0:
                mob.set_color(self.edge_color)
                mob.remove_updater(color_updater)
                mob._phase_color_updater = None

        edge._phase_color_updater = color_updater
        edge.add_updater(color_updater)


    def _flash_edges(self, edge_mobjects: list[Any], color) -> None:
        """
        Start a non-blocking temporary colour highlight on several edges.
        """
        for edge in edge_mobjects:
            if edge is not None:
                self._temporary_edge_color(edge, color)

    def _resolve_merge_target(
        self,
        vertices: list[int],
        target: np.ndarray,
        *,
        min_dist: float = 0.70,
        max_shift: float = 0.80,
        iterations: int = 20,
    ) -> np.ndarray:
        """
        Slightly displace a merge target to avoid landing too close to
        existing vertices that are not being merged.
        """
        merged = set(vertices)
        fixed_points = [
            p for v, p in self.layout.positions.items()
            if v not in merged
        ]
        if not fixed_points:
            return target

        adjusted = np.array(target, dtype=float)
        original = np.array(target, dtype=float)

        for _ in range(iterations):
            push = np.zeros(3)
            too_close = False
            for p in fixed_points:
                delta = adjusted - p
                dist = float(np.linalg.norm(delta[:2]))
                if dist < 1e-9:
                    delta = np.array([1.0, 0.0, 0.0])
                    dist = 1.0
                if dist < min_dist:
                    too_close = True
                    push += (delta / dist) * (min_dist - dist)

            if not too_close:
                break

            n = float(np.linalg.norm(push[:2]))
            if n > 1e-9:
                adjusted += 0.35 * push / n

            shift = adjusted - original
            shift_norm = float(np.linalg.norm(shift[:2]))
            if shift_norm > max_shift:
                adjusted = original + shift * (max_shift / shift_norm)
                break

        return adjusted

    def _fold_rotation_plan(
        self,
        vertices: list[int],
        fold_edges: list[tuple[int, int, str]],
    ) -> tuple[int, np.ndarray] | None:
        """
        Return (pivot_vertex, merge_target) for a fold if all edges share one
        endpoint outside ``vertices``.  The merge target is chosen on a circle
        around the pivot to avoid the collapse-to-point behaviour.
        """
        if not fold_edges:
            return None

        verts = set(vertices)
        out_pivots = {u for u, v, _ in fold_edges if v in verts and u not in verts}
        in_pivots = {v for u, v, _ in fold_edges if u in verts and v not in verts}

        pivot = None
        if len(out_pivots) == 1:
            pivot = next(iter(out_pivots))
        elif len(in_pivots) == 1:
            pivot = next(iter(in_pivots))
        if pivot is None or pivot not in self.dots:
            return None

        pivot_pos = self.dots[pivot].get_center()
        radii = []
        angles = []
        for v in vertices:
            if v not in self.dots:
                continue
            d = self.dots[v].get_center() - pivot_pos
            r = float(np.linalg.norm(d[:2]))
            if r < 1e-6:
                continue
            radii.append(r)
            angles.append(float(np.arctan2(d[1], d[0])))

        if not radii:
            return None

        def midpoint_angle(a0: float, a1: float) -> float:
            delta = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
            return a0 + 0.5 * delta

        def largest_gap_angle(angles_blocking: list[float], fallback: float) -> float:
            if not angles_blocking:
                return fallback
            used = sorted(a % (2 * np.pi) for a in angles_blocking)
            if len(used) == 1:
                return (used[0] + np.pi) % (2 * np.pi)

            best_gap = -1.0
            best_i = 0
            for i, a in enumerate(used):
                b = used[(i + 1) % len(used)]
                gap = (b - a) % (2 * np.pi)
                if gap > best_gap:
                    best_gap = gap
                    best_i = i
            return (used[best_i] + 0.5 * best_gap) % (2 * np.pi)

        if len(angles) == 2:
            # Rotate both edges toward each other: pick the midpoint angle
            # along the shortest angular path.
            a0, a1 = angles
            base_target_angle = midpoint_angle(a0, a1)
        else:
            mean_s = float(np.mean(np.sin(angles)))
            mean_c = float(np.mean(np.cos(angles)))
            if abs(mean_s) + abs(mean_c) < 1e-8:
                base_target_angle = angles[0]
            else:
                base_target_angle = float(np.arctan2(mean_s, mean_c))

        # Choose the fold direction in the largest free angular gap among
        # pivot-incident edges not involved in this fold.
        blocking_angles = []
        seen_dirs = set()
        for label in self.graph.mat:
            if label.endswith("^-1"):
                continue

            for w_arr in np.nonzero(self.graph.mat[label][pivot])[0]:
                w = int(w_arr)
                if w == pivot or w in verts:
                    continue
                if w in self.dots:
                    p_w = self.dots[w].get_center()
                elif self.layout.has(w):
                    p_w = self.layout.get(w)
                else:
                    continue
                d = p_w - pivot_pos
                if np.linalg.norm(d[:2]) < 1e-9:
                    continue
                ang = float(np.arctan2(d[1], d[0]))
                key = round(ang, 4)
                if key not in seen_dirs:
                    seen_dirs.add(key)
                    blocking_angles.append(ang)

            for w_arr in np.nonzero(self.graph.mat[label][:, pivot])[0]:
                w = int(w_arr)
                if w == pivot or w in verts:
                    continue
                if w in self.dots:
                    p_w = self.dots[w].get_center()
                elif self.layout.has(w):
                    p_w = self.layout.get(w)
                else:
                    continue
                d = p_w - pivot_pos
                if np.linalg.norm(d[:2]) < 1e-9:
                    continue
                ang = float(np.arctan2(d[1], d[0]))
                key = round(ang, 4)
                if key not in seen_dirs:
                    seen_dirs.add(key)
                    blocking_angles.append(ang)

        target_angle = largest_gap_angle(blocking_angles, base_target_angle)

        # Keep the folded edges from shrinking by using at least the largest
        # current radius during alignment.
        target_radius = max(radii)
        target = pivot_pos + target_radius * np.array(
            [np.cos(target_angle), np.sin(target_angle), 0.0]
        )
        return pivot, target

    def _run_fold_rotation(self, vertices: list[int], pivot: int, target: np.ndarray) -> None:
        """
        Rotate vertices around ``pivot`` to ``target`` along circular arcs.

        If a vertex is closer to the pivot than the target radius, it first
        moves radially outward so the subsequent arc rotation does not shrink
        the fold edge.
        """
        pivot_pos = self.dots[pivot].get_center()
        target_vec = target - pivot_pos
        target_radius = float(np.linalg.norm(target_vec[:2]))
        target_angle = float(np.arctan2(target_vec[1], target_vec[0]))

        radial_anims = []
        rotate_anims = []

        for v in vertices:
            if v not in self.dots:
                continue
            start = self.dots[v].get_center()
            d = start - pivot_pos
            r = float(np.linalg.norm(d[:2]))
            if r < 1e-6:
                continue
            start_angle = float(np.arctan2(d[1], d[0]))

            # Phase 1: optional radial move to avoid edge shrink.
            arc_start = start
            if r + 1e-6 < target_radius:
                radial_target = pivot_pos + target_radius * np.array(
                    [np.cos(start_angle), np.sin(start_angle), 0.0]
                )
                radial_anims.append(self.dots[v].animate.move_to(radial_target))
                if v in self.labels:
                    shift = radial_target - start
                    radial_anims.append(self.labels[v].animate.shift(shift))
                arc_start = radial_target

            # Phase 2: rotate around the pivot.
            delta = (target_angle - start_angle + np.pi) % (2 * np.pi) - np.pi
            arc_path = Arc(
                radius=target_radius,
                start_angle=start_angle,
                angle=delta,
                arc_center=pivot_pos,
            )
            rotate_anims.append(MoveAlongPath(self.dots[v], arc_path))

            if v in self.labels:
                # Preserve the label offset relative to the moving vertex.
                label_offset = self.labels[v].get_center() - start
                label_path = Arc(
                    radius=target_radius,
                    start_angle=start_angle,
                    angle=delta,
                    arc_center=pivot_pos + label_offset,
                )
                rotate_anims.append(MoveAlongPath(self.labels[v], label_path))

        if radial_anims:
            self.scene.play(
                AnimationGroup(*radial_anims),
                run_time=max(self.run_time * 0.45 * self.fold_rotate_time_factor, 0.20),
            )
        if rotate_anims:
            self.scene.play(
                AnimationGroup(*rotate_anims),
                run_time=max(self.run_time * self.fold_rotate_time_factor, 0.40),
                rate_func=smooth,
            )

    def _with_dynamic_incident_edges(
        self,
        moving_vertices: set[int],
        *,
        fold_edges: list[tuple[int, int, str]] | None = None,
    ) -> list[tuple[Any, Any]]:
        """
        Make every edge incident to a moving vertex follow its endpoints.

        Any tracked edge whose endpoint distance decreases gains absolute
        curvature. If its endpoints coincide, it settles into a loop.
        """
        tracked = []

        for key, edge in self.edges.items():
            u, v, _ = key

            if u not in moving_vertices and v not in moving_vertices:
                continue

            rad = self.edge_curvatures.get(key, 0.0)

            initial_p_u = np.array(
                self.dots[u].get_center()
                if u in self.dots
                else self.layout.get(u),
                dtype=float,
            )

            initial_p_v = np.array(
                self.dots[v].get_center()
                if v in self.dots
                else self.layout.get(v),
                dtype=float,
            )

            initial_chord = initial_p_v - initial_p_u

            initial_direction = initial_chord.copy()

            def updater(
                mob,
                *,
                ekey=key,
                erad=rad,
                original_direction=initial_direction,
            ):
                a, b, _ = ekey

                p_a = (
                    self.dots[a].get_center()
                    if a in self.dots
                    else self.layout.get(a)
                )

                p_b = (
                    self.dots[b].get_center()
                    if b in self.dots
                    else self.layout.get(b)
                )

                color = mob.get_color()

                new_edge = self._all_make_edge(
                    p_a,
                    p_b,
                    "label",
                    rad=erad,
                    initial_direction=original_direction,
                )
                new_edge.set_color(color)
                mob.become(new_edge)

            edge.add_updater(updater)
            tracked.append((edge, updater))

        return tracked

    def _clear_dynamic_incident_edges(self, tracked: list[tuple[Any, Any]]) -> None:
        for edge, updater in tracked:
            edge.remove_updater(updater)

    # -- operations ------------------------------------------------------

    def add_vertex(self, v: int, parent: int) -> None:
        """Introduce vertex ``v`` at a free position next to ``parent``."""
        self.layout.place_new(v, parent)
        dot, lbl = self._make_vertex(v)
        self.dots[v] = dot
        parent_pos = self.layout.get(parent)
        anims = [GrowFromPoint(dot, parent_pos)]
        if lbl is not None:
            self.labels[v] = lbl
            anims.append(GrowFromPoint(lbl, parent_pos))
        self.scene.play(AnimationGroup(*anims), run_time=self.run_time)
    def _tangent_direction(
        self,
        a: int,
        b: int,
        rad: float,
        at: int,
    ) -> np.ndarray:
        """
        Return the unit tangent of the cubic Bezier edge a -> b.

        At a, the tangent points away from a.
        At b, the tangent points towards b.
        """
        if at not in (a, b):
            raise ValueError("at must be an endpoint of the edge")

        curve = self._all_make_edge(
            self.layout.get(a),
            self.layout.get(b),
            "",
            rad=rad,
        )

        points = curve.get_points()

        if at == a:
            direction = points[1] - points[0]
        else:
            direction = points[-2] - points[-1]

        direction = direction[:2]

        norm = float(np.linalg.norm(direction))

        if norm < 1e-9:
            return np.zeros(2)

        return direction / norm

    def _min_endpoint_gap(
        self,
        u: int,
        v: int,
        rad: float,
        label: str,
    ) -> float:        
        """
        Smallest angular gap between the proposed arc (u, v, rad) and any
        existing edge incident to u or v, measured at the shared vertex.

        * At u: only outgoing edges from u.
        * At v: both outgoing and incoming edges at v.

        Returns radians in [0, pi].  ``inf`` if nothing incident exists.
        """
        dir_u = self._tangent_direction(u, v, rad, at=u)
        dir_v = self._tangent_direction(u, v, rad, at=v)
        min_gap = float("inf")

        # --- At u: other outgoing edges from u ---
        for other_label in self.graph.mat:
            if other_label.endswith("^-1"):
                continue
            for w_arr in np.nonzero(self.graph.mat[other_label][u])[0]:
                w = int(w_arr)
                if w == u:
                    continue
                if w==v and other_label==label: #This avoids comparing the edge to itself.
                    continue
                other = self._tangent_direction(u, w, 0.0, at=u)
                gap = float(np.arccos(np.clip(np.dot(dir_u, other), -1.0, 1.0)))
                min_gap = min(min_gap, gap)

        # --- At u: other incoming edges to u ---

        for other_label in self.graph.mat:
            if other_label.endswith("^-1"):
                continue
            for w_arr in np.nonzero(self.graph.mat[other_label][:,u])[0]:
                w = int(w_arr)
                if w == u:
                    continue
                
                other = self._tangent_direction(w, u, 0.0, at=u)
                gap = float(np.arccos(np.clip(np.dot(dir_u, other), -1.0, 1.0)))
                min_gap = min(min_gap, gap)

        # --- At v: outgoing edges from v ---
        for other_label in self.graph.mat:
            if other_label.endswith("^-1"):
                continue
            for w_arr in np.nonzero(self.graph.mat[other_label][v])[0]:
                w = int(w_arr)
                if w == v:
                    continue
                
                other = self._tangent_direction(v, w, 0.0, at=v)
                gap = float(np.arccos(np.clip(np.dot(dir_v, other), -1.0, 1.0)))
                min_gap = min(min_gap, gap)

        # --- At v: incoming edges to v ---
        for other_label in self.graph.mat:
            if other_label.endswith("^-1"):
                continue
            for w_arr in np.nonzero(self.graph.mat[other_label][:, v])[0]:
                w = int(w_arr)
                if w == v:
                    continue
                if w==u and other_label==label: #This avoids comparing the edge to itself.
                    continue
                other = self._tangent_direction(w, v, 0.0, at=v)
                gap = float(np.arccos(np.clip(np.dot(dir_v, other), -1.0, 1.0)))
                min_gap = min(min_gap, gap)

        return min_gap

    def _best_curvature(
        self,
        u: int,
        v: int,
        label: str,
        *,
        min_gap: float = np.pi / 12,       # 15 degrees
        candidates=(-0.35, -0.25, -0.15, 0.0, 0.15, 0.25, 0.35),
    ) -> float:
        """
        Return the curvature that keeps the arc (u, v) as far as possible
        from other edges incident to u or v.

        If the straight version already meets ``min_gap``, returns 0.0
        without trying the curved candidates.
        """
        best_rad = 0.0
        best_gap = self._min_endpoint_gap(u, v, 0.0, label)
        if best_gap >= min_gap:
            return 0.0

        for rad in candidates:
            if abs(rad) < 1e-6:
                continue
            gap = self._min_endpoint_gap(u, v, rad, label)
            if gap > best_gap:
                best_gap = gap
                best_rad = rad
        return best_rad

    def _update_local_curvatures(
        self,
        affected_vertices: set[int],
    ) -> None:
        """
        Re-evaluate curvature only in the neighbourhood affected by
        a glue operation.
        """
        changed = []

        # Find all edges incident to the affected vertex
        affected_edges = {
            key
            for key in self.edges
            if key[0] in affected_vertices or key[1] in affected_vertices
        }

        for key in affected_edges:
            u, v, label = key

            # Loops already acquired their geometry during the fold.
            if u == v:
                continue

            old_rad = self.edge_curvatures.get(key, 0.0)

            new_rad = self._best_curvature(
                u,
                v,
                label
            )

            if abs(new_rad - old_rad) < 1e-6:
                continue

            edge = self.edges[key]

            target = self._all_make_edge(
                self.layout.get(u),
                self.layout.get(v),
                label,
                rad=new_rad,
            )
            target.set_color(edge.get_color())

            if target is None:
                continue

            changed.append(
                (key, edge, target, new_rad)
            )

        if changed:
            self.scene.play(
                *[
                    edge.animate.become(target)
                    for _, edge, target, _ in changed
                ],
                run_time=max(
                    self.run_time * 0.5,
                    0.2,
                ),
            )

        for key, _, _, new_rad in changed:
            self.edge_curvatures[key] = new_rad

    # def add_edge(self, u: int, v: int, label: str, *, flash_phase: bool = True) -> None:
    #     """
    #     Add an edge to the underlying graph and animate it.

    #     If ``v == -1``, a new vertex is created first.
    #     """

    #     if v == -1:
    #         new_v = self.graph.n_verts              # the id the graph will assign
    #         self.add_vertex(new_v, u)               # place it in the layout
    #         rad = 0                                 
    #         self.graph.add_edge(u, -1, label)       # graph creates vertex at new_v
        
    #     else:
    #         new_v = v
    #         rad = self._best_curvature(u, v)
    #         self.graph.add_edge(u, v, label)

   

    #     key = (u, new_v, label)

    #     edge = self._make_edge(
    #         u,
    #         new_v,
    #         label,
    #         rad=rad,
    #     )

    #     if edge is None:
    #         return

    #     self.edges[key] = edge
    #     self.edge_curvatures[key] = rad

    #     # The edge must already be green when Create starts.
    #     if flash_phase:
    #         edge.set_color(self.grow_color)

    #     self.scene.play(
    #         Create(edge),
    #         run_time=self.run_time,
    #     )

    #     # Start the non-blocking timer after Create finishes.
    #     if flash_phase:
    #         self._temporary_edge_color(
    #             edge,
    #             self.grow_color,
    #         )


    def before_glue(
        self,
        vertices: tuple[int, ...],
        fold_edges: tuple[tuple[int, int, str], ...],
        reason: str,
    ):
        vertices = sorted(set(vertices))
        fold_edges = list(fold_edges)
        is_fold = reason == "folding"
        if len(vertices) <= 1:
            return

        if reason == "wedge": # wedge gluing is a special case where we don't animate the glue, but we still need to record the affected vertices and the target position for the survivor vertex.
            survivor = vertices[0]
            drops = vertices[1:]
            merged = set(vertices)

            affected_vertices = set(vertices)

            for u, v, _ in self.edges:
                if u in merged or v in merged:
                    affected_vertices.update((u, v))

            self._pending_glue = {
                "vertices": vertices,
                "survivor": survivor,
                "drops": drops,
                "affected_vertices": affected_vertices,
                "old_edge_mobjects": dict(self.edges),
                "target": self.layout.get(survivor).copy(),
            }

            return

        merged = set(vertices)
        survivor = vertices[0]

        # -------------------------------------------------------------
        # 1. Choose the merge target
        # -------------------------------------------------------------

        if is_fold:
            target = np.mean(
                [self.layout.get(v) for v in vertices],
                axis=0,
            )
            target = self._resolve_merge_target(vertices, target)
        else:
            target = self.layout.get(survivor).copy()

        # -------------------------------------------------------------
        # 2. Highlight the actual fold edges
        # -------------------------------------------------------------

        if is_fold:
            self._flash_edges(
                [
                    self.edges[key]
                    for key in fold_edges
                    if key in self.edges
                ],
                self.fold_color,
            )

        # -------------------------------------------------------------
        # 3. Determine the local neighbourhood affected by the glue
        #
        # Do this BEFORE changing vertex numbers.
        #
        # We include:
        #   - every vertex being glued;
        #   - every vertex adjacent to one of those vertices.
        #
        # These are exactly the vertices whose neighbour-direction
        # caches can become invalid when the glued vertices move.
        # -------------------------------------------------------------

        affected_vertices = set(vertices)

        for u, v, _ in self.edges:
            if u in merged or v in merged:
                affected_vertices.add(u)
                affected_vertices.add(v)

        # Take a snapshot of the old edge registry before topology changes.
        old_edge_mobjects = dict(self.edges)

        # -------------------------------------------------------------
        # 4. Make all incident edges follow the moving vertices
        # -------------------------------------------------------------

        moving_vertices = set(vertices)

        tracked_edges = self._with_dynamic_incident_edges(
            moving_vertices,
        )

        # -------------------------------------------------------------
        # 5. Optional fold alignment
        # -------------------------------------------------------------

        if fold_edges:
            rotation_plan = self._fold_rotation_plan(
                vertices,
                fold_edges,
            )

            if rotation_plan is not None:
                pivot, rotated_target = rotation_plan

                self._run_fold_rotation(
                    vertices,
                    pivot,
                    rotated_target,
                )

                target = rotated_target

        # -------------------------------------------------------------
        # 6. Animate the actual identification
        # -------------------------------------------------------------
        needs_movement = any(
            np.linalg.norm(
                self.dots[v].get_center() - target
            ) > 1e-6
            for v in vertices
        )

        if needs_movement:
            # Your existing movement animation.
            anims = []

            for v in vertices:
                start = (
                    self.dots[v].get_center()
                    if v in self.dots
                    else self.layout.get(v)
                )

                path = Line(start, target)

                anims.append(
                    MoveAlongPath(
                        self.dots[v],
                        path,
                    )
                )

                if v in self.labels:
                    label_offset = (
                        self.labels[v].get_center() - start
                    )

                    path_lbl = Line(
                        self.labels[v].get_center(),
                        target + label_offset,
                    )

                    anims.append(
                        MoveAlongPath(
                            self.labels[v],
                            path_lbl,
                        )
                    )

            self.scene.play(
                AnimationGroup(*anims),
                run_time=self.run_time * self.fold_rotate_time_factor,
                rate_func=smooth,
            )

            # Make sure dynamic edges see the exact final positions.
            for edge, _ in tracked_edges:
                edge.update(0)

            self._clear_dynamic_incident_edges(
                tracked_edges
            )

        # -------------------------------------------------------------
        # 7. Remove the visual copies of dropped vertices
        # -------------------------------------------------------------

        drops = [
            v
            for v in vertices
            if v != survivor
        ]

        fade_targets = [
            self.dots[v]
            for v in drops
            if v in self.dots
        ]

        fade_targets += [
            self.labels[v]
            for v in drops
            if v in self.labels
        ]

        if fade_targets:
            self.scene.play(
                FadeOut(VGroup(*fade_targets)),
                run_time=self.run_time / 2,
            )
        self._pending_glue = {
            "vertices": vertices,
            "survivor": survivor,
            "drops": drops,
            "affected_vertices": affected_vertices,
            "old_edge_mobjects": old_edge_mobjects,
            "target": target,
        }

    def after_glue(
        self,
        vertex_map: dict[int, int],
    ) -> None:
        if self._pending_glue is None:
            raise RuntimeError(
                "after_glue called without a preceding before_glue"
            )

        pending = self._pending_glue

        survivor = pending["survivor"]
        drops = pending["drops"]
        target = pending["target"]

        self.layout.positions[survivor] = np.array(
            target,
            dtype=float,
        )

        for v in drops:
            self.layout.merge(
                survivor,
                v,
                at=target,
            )

            self.dots.pop(v, None)
            self.labels.pop(v, None)

        for removed in sorted(drops, reverse=True):
            self._apply_shift(
                removed,
                shift_edges=False,
            )

        affected_vertices = {
            vertex_map[v]
            for v in pending["affected_vertices"]
        }

        self._reconcile_edges_after_glue(
            pending["old_edge_mobjects"],
            vertices=pending["vertices"],
            survivor=survivor,
            drops=drops,
        )

        self._refresh_neighbour_angles(
            affected_vertices,
        )

        self._update_local_curvatures(
            affected_vertices,
        )
        basepoint = self.graph.basepoint
        self.dots[basepoint].set_color(YELLOW)
        if basepoint in self.labels:
            self.labels[basepoint].set_color(YELLOW)
        self._pending_glue = None


    def after_wedge_expansion(
        self,
        other: Graph,
        vertex: int,
        other_vertex: int,
    ) -> None:
        """
        Animate the incoming graph fading into the existing graph.

        The incoming graph is initially displaced from its final
        position. During the animation, it fades in and moves
        towards the attachment vertex.

        The actual vertex identification is subsequently handled
        by before_glue() and after_glue().
        """

        pending = self._pending_wedge

        if pending is None:
            raise RuntimeError(
                "Wedge expansion without a preceding before_Wedge."
            )

        n1 = pending["n1"]

        # ---------------------------------------------------------
        # 1. Compute a layout for the incoming graph
        # ---------------------------------------------------------

        nx_graph = other.to_networkx()

        if other.n_verts == 1:
            raw = {0: np.zeros(2)}
        else:
            raw = nx.kamada_kawai_layout(nx_graph)

        # Rescale so that the median edge length agrees with
        # the existing graph's edge_length.

        edge_lengths = [
            np.linalg.norm(
                np.array(raw[u]) - np.array(raw[v])
            )
            for u, v in nx_graph.edges()
            if u != v
        ]

        median_length = (
            float(np.median(edge_lengths))
            if edge_lengths
            else 1.0
        )

        scale = (
            self.edge_length / median_length
            if median_length > 1e-9
            else 1.0
        )

        # ---------------------------------------------------------
        # 2. Position the incoming graph relative to the
        #    attachment vertex
        # ---------------------------------------------------------

        attachment_position = self.layout.get(vertex).copy()

        attachment_raw = np.array(
            raw[other_vertex],
            dtype=float,
        )

        for j in range(other.n_verts):

            p = np.array(raw[j], dtype=float)

            relative_position = (
                p - attachment_raw
            ) * scale

            final_position = (
                attachment_position
                + np.array([
                    relative_position[0],
                    relative_position[1],
                    0.0,
                ])
            )

            # Temporary index in the disjoint union.
            temporary_index = n1 + j

            self.layout.init_vertex(
                temporary_index,
                final_position,
            )

        # ---------------------------------------------------------
        # 3. Construct the incoming vertices
        # ---------------------------------------------------------

        incoming = VGroup()

        for j in range(other.n_verts):

            temporary_index = n1 + j

            if j == other_vertex:
                # Use the existing attachment vertex.
                self.dots[temporary_index] = self.dots[vertex]
                continue
            
            dot, lbl = self._make_vertex(
                temporary_index
            )

            self.dots[temporary_index] = dot

            incoming.add(dot)

            if lbl is not None:
                self.labels[temporary_index] = lbl
                incoming.add(lbl)

        # ---------------------------------------------------------
        # 4. Construct the incoming edges
        # ---------------------------------------------------------

        for label in other.mat:

            if label.endswith("^-1"):
                continue

            for u, v in np.argwhere(other.mat[label]):

                u = int(u)
                v = int(v)

                temporary_u = n1 + u
                temporary_v = n1 + v

                key = (
                    temporary_u,
                    temporary_v,
                    label,
                )

                rad = 0.0

                edge = self._all_make_edge(
                    self.layout.get(temporary_u),
                    self.layout.get(temporary_v),
                    label,
                    rad=rad,
                )

                if edge is None:
                    continue

                self.edges[key] = edge
                self.edge_curvatures[key] = rad

                incoming.add(edge)

        # ---------------------------------------------------------
        # 5. Choose the initial displacement
        # ---------------------------------------------------------

        # The incoming graph starts to the right of its
        # final position and moves towards the attachment.

        displacement = np.array([
            2.0 * self.edge_length,
            0.0,
            0.0,
        ])

        # ---------------------------------------------------------
        # 6. Animate the wedge expansion
        # ---------------------------------------------------------

        self.scene.play(
            FadeIn(
                incoming,
                shift=displacement,
            ),
            run_time=self.run_time * 2,
            rate_func=smooth,
        )

        # ---------------------------------------------------------
        # 7. Refresh neighbour directions
        # ---------------------------------------------------------

        self._refresh_neighbour_angles(
            set(range(n1, self.graph.n_verts))
            | {vertex}
        )

    def after_Wedge(
        self,
        other: Graph,
        vertex: int,
        other_vertex: int,
        vertex_map: dict[int, int],
    ) -> None:
        """
        Finish the wedge animation.

        Vertex identification and visual reconciliation have
        already been handled by the glue observer hooks.
        """

        if self._pending_wedge is None:
            raise RuntimeError(
                "after_Wedge called without before_Wedge."
            )

        self._pending_wedge = None

    
    # def glue(
    #     self,
    #     vertices: list[int],
    #     *,
    #     merge_at: str = "survivor",
    #     fold_edges: list[tuple[int, int, str]] | None = None,
    #     flash_phase: bool = False,
    # ) -> None:
    #     """
    #     Glue the given vertices and animate the identification.

    #     The operation proceeds in four stages:

    #     1. Determine the merge target and animate the vertices/incident edges.
    #     2. Update the mathematical graph and vertex bookkeeping.
    #     3. Reconcile pre-glue edge keys with the post-glue graph.
    #     4. Locally refresh neighbour directions and visual curvatures.
    #     """
    #     vertices = sorted(set(vertices))

    #     if len(vertices) <= 1:
    #         return

    #     merged = set(vertices)
    #     survivor = vertices[0]

    #     # -------------------------------------------------------------
    #     # 1. Choose the merge target
    #     # -------------------------------------------------------------

    #     if merge_at == "survivor":
    #         target = self.layout.get(survivor).copy()
    #     else:
    #         target = np.mean(
    #             [self.layout.get(v) for v in vertices],
    #             axis=0,
    #         )
    #         target = self._resolve_merge_target(
    #             vertices,
    #             target,
    #         )

    #     # -------------------------------------------------------------
    #     # 2. Highlight the actual fold edges
    #     # -------------------------------------------------------------

    #     if flash_phase and fold_edges:
    #         highlighted = [
    #             self.edges[key]
    #             for key in fold_edges
    #             if key in self.edges
    #         ]

    #         self._flash_edges(
    #             highlighted,
    #             self.fold_color,
    #         )

    #     # -------------------------------------------------------------
    #     # 3. Determine the local neighbourhood affected by the glue
    #     #
    #     # Do this BEFORE changing vertex numbers.
    #     #
    #     # We include:
    #     #   - every vertex being glued;
    #     #   - every vertex adjacent to one of those vertices.
    #     #
    #     # These are exactly the vertices whose neighbour-direction
    #     # caches can become invalid when the glued vertices move.
    #     # -------------------------------------------------------------

    #     affected_vertices = set(vertices)

    #     for u, v, _ in self.edges:
    #         if u in merged or v in merged:
    #             affected_vertices.add(u)
    #             affected_vertices.add(v)

    #     # Take a snapshot of the old edge registry before topology changes.
    #     old_edge_mobjects = dict(self.edges)

    #     # -------------------------------------------------------------
    #     # 4. Make all incident edges follow the moving vertices
    #     # -------------------------------------------------------------

    #     moving_vertices = set(vertices)

    #     tracked_edges = self._with_dynamic_incident_edges(
    #         moving_vertices,
    #     )

    #     # -------------------------------------------------------------
    #     # 5. Optional fold alignment
    #     # -------------------------------------------------------------

    #     if fold_edges:
    #         rotation_plan = self._fold_rotation_plan(
    #             vertices,
    #             fold_edges,
    #         )

    #         if rotation_plan is not None:
    #             pivot, rotated_target = rotation_plan

    #             self._run_fold_rotation(
    #                 vertices,
    #                 pivot,
    #                 rotated_target,
    #             )

    #             target = rotated_target

    #     # -------------------------------------------------------------
    #     # 6. Animate the actual identification
    #     # -------------------------------------------------------------

    #     anims = []

    #     for v in vertices:
    #         start = (
    #             self.dots[v].get_center()
    #             if v in self.dots
    #             else self.layout.get(v)
    #         )

    #         path = Line(start, target)

    #         anims.append(
    #             MoveAlongPath(
    #                 self.dots[v],
    #                 path,
    #             )
    #         )

    #         if v in self.labels:
    #             label_offset = (
    #                 self.labels[v].get_center() - start
    #             )

    #             path_lbl = Line(
    #                 self.labels[v].get_center(),
    #                 target + label_offset,
    #             )

    #             anims.append(
    #                 MoveAlongPath(
    #                     self.labels[v],
    #                     path_lbl,
    #                 )
    #             )

    #     self.scene.play(
    #         AnimationGroup(*anims),
    #         run_time=self.run_time * self.fold_rotate_time_factor,
    #         rate_func=smooth,
    #     )

    #     # Make sure dynamic edges see the exact final positions.
    #     for edge, _ in tracked_edges:
    #         edge.update(0)

    #     self._clear_dynamic_incident_edges(
    #         tracked_edges
    #     )

    #     # -------------------------------------------------------------
    #     # 7. Remove the visual copies of dropped vertices
    #     # -------------------------------------------------------------

    #     drops = [
    #         v
    #         for v in vertices
    #         if v != survivor
    #     ]

    #     fade_targets = [
    #         self.dots[v]
    #         for v in drops
    #         if v in self.dots
    #     ]

    #     fade_targets += [
    #         self.labels[v]
    #         for v in drops
    #         if v in self.labels
    #     ]

    #     if fade_targets:
    #         self.scene.play(
    #             FadeOut(VGroup(*fade_targets)),
    #             run_time=self.run_time / 2,
    #         )

    #     # -------------------------------------------------------------
    #     # 8. Update layout positions
    #     # -------------------------------------------------------------

    #     self.layout.positions[survivor] = np.array(
    #         target,
    #         dtype=float,
    #     )

    #     for v in drops:
    #         self.layout.merge(
    #             survivor,
    #             v,
    #             at=target,
    #         )

    #         self.dots.pop(v, None)
    #         self.labels.pop(v, None)

    #     # -------------------------------------------------------------
    #     # 9. Perform the actual mathematical graph operation
    #     # -------------------------------------------------------------

    #     self.graph.glue(vertices)

    #     # -------------------------------------------------------------
    #     # 10. Renumber layout/dot/label bookkeeping
    #     # -------------------------------------------------------------

    #     for removed in sorted(drops, reverse=True):
    #         self._apply_shift(
    #             removed,
    #             shift_edges=False,
    #         )

    #     # -------------------------------------------------------------
    #     # 11. Map the affected OLD vertex numbers to their NEW numbers
    #     # -------------------------------------------------------------

    #     affected_vertices_after_glue = {
    #         self._map_vertex_after_glue(
    #             vertex,
    #             merged=merged,
    #             survivor=survivor,
    #             drops=drops,
    #         )
    #         for vertex in affected_vertices
    #     }

    #     # Only retain vertices which actually exist after the glue.
    #     affected_vertices_after_glue = {
    #         vertex
    #         for vertex in affected_vertices_after_glue
    #         if self.layout.has(vertex)
    #     }

    #     # -------------------------------------------------------------
    #     # 12. Reconcile edge bookkeeping
    #     #
    #     # No visual morphing here. Surviving mobjects keep exactly the
    #     # geometry produced during the fold animation.
    #     # -------------------------------------------------------------

    #     self._reconcile_edges_after_glue(
    #         old_edge_mobjects,
    #         vertices=vertices,
    #         survivor=survivor,
    #         drops=drops,
    #     )

    #     # -------------------------------------------------------------
    #     # 13. Locally refresh neighbour-direction information
    #     #
    #     # This replaces the old global _rebuild_angle_slots().
    #     # -------------------------------------------------------------

    #     self._refresh_neighbour_angles(
    #         affected_vertices_after_glue
    #     )

    #     # -------------------------------------------------------------
    #     # 14. Locally reconsider visual curvature
    #     #
    #     # This is separate from neighbour angles. Curvature changes
    #     # affect tangent geometry, but do not change which direction
    #     # neighbouring vertices occupy.
    #     # -------------------------------------------------------------

    #     self._update_local_curvatures(
    #         affected_vertices_after_glue
    #     )


    def _final_positive_edge_keys(self) -> set[tuple[int, int, str]]:
        keys: set[tuple[int, int, str]] = set()
        for label in self.graph.mat:
            if label.endswith("^-1"):
                continue
            for u, v in np.argwhere(self.graph.mat[label]):
                keys.add((int(u), int(v), label))
        return keys

    def _map_vertex_after_glue(
        self,
        v: int,
        *,
        merged: set[int],
        survivor: int,
        drops: list[int],
    ) -> int:
        if v in merged:
            return survivor
        shift = sum(1 for d in drops if d < v)
        return v - shift

    def _reconcile_edges_after_glue(
        self,
        old_edge_mobjects: dict[tuple[int, int, str], Any],
        *,
        vertices: list[int],
        survivor: int,
        drops: list[int],
    ) -> set[tuple[int, int, str]]:
        """
        Remap edge bookkeeping after glue without changing surviving
        edge geometry.

        Returns the set of final edge keys whose local geometry may
        need to be reconsidered.
        """
        merged = set(vertices)
        final_keys = self._final_positive_edge_keys()

        old_curvatures = dict(self.edge_curvatures)

        new_edges = {}
        new_curvatures = {}

        to_remove = []

        for old_key, edge in old_edge_mobjects.items():
            u, v, label = old_key

            new_u = self._map_vertex_after_glue(
                u,
                merged=merged,
                survivor=survivor,
                drops=drops,
            )

            new_v = self._map_vertex_after_glue(
                v,
                merged=merged,
                survivor=survivor,
                drops=drops,
            )

            new_key = (new_u, new_v, label)

            if new_key not in final_keys:
                to_remove.append(edge)
                continue

            if new_key in new_edges:
                to_remove.append(edge)
                continue

            new_edges[new_key] = edge
            new_curvatures[new_key] = old_curvatures.get(
                old_key,
                0.0,
            )

        if to_remove:
            self.scene.remove(*to_remove)

        missing = final_keys - set(new_edges)

        if missing:
            raise RuntimeError(
                "Glue produced final edges with no pre-glue visual edge: "
                f"{missing}"
            )

        self.edges = new_edges
        self.edge_curvatures = new_curvatures


    def _redraw_edges(self) -> None:
        """
        Fade out all current edge mobjects and fade in a fresh set with
        recomputed curvature.

        Cheap enough for graphs with a few hundred edges; if you ever
        work with thousands, restrict this to edges incident to vertices
        whose positions or neighbours changed.
        """
        if self.edges:
            self.scene.play(
                FadeOut(VGroup(*self.edges.values())),
                run_time=self.run_time / 2,
            )
        self.edges = {}

        curvatures = self._compute_edge_curvatures()
        new_mobjects = []
        for label in self.graph.mat:
            if label.endswith("^-1"):
                continue
            for u, v in np.argwhere(self.graph.mat[label]):
                u, v = int(u), int(v)
                edge = self._all_make_edge(
                    self.layout.get(u),
                    self.layout.get(v),
                    label,
                    rad=curvatures.get((u, v, label), 0.0),
                )
                if edge is None:
                    continue
                self.edges[(u, v, label)] = edge
                new_mobjects.append(edge)

        if new_mobjects:
            self.scene.play(
                FadeIn(VGroup(*new_mobjects)),
                run_time=self.run_time / 2,
            )
    def _apply_shift(self, removed: int, *, shift_edges: bool = True) -> None:
        """After removing index ``removed``, shift every higher index down by 1."""
        def shift(d):
            return {
                (k - 1 if isinstance(k, int) and k > removed else k): val
                for k, val in d.items()
            }
        self.dots = shift(self.dots)
        self.labels = shift(self.labels)
        if shift_edges:
            self.edges = {
                (
                    (k[0] - 1 if k[0] > removed else k[0],
                     k[1] - 1 if k[1] > removed else k[1],
                     k[2])
                ): val
                for k, val in self.edges.items()
            }
        self.layout.renumber_after_removal(removed)

    # def fold(self, *, max_iterations: int = 1000) -> None:
    #     """
    #     Run your Graph.fold, but emit a glue call for each identification
    #     so the animation can show them one at a time.
    #     """
    #     for _ in range(max_iterations):
    #         fold_found = False
    #         for label in self.graph.mat:
    #             if label.endswith("^-1"):
    #                 continue
    #             for vertex in range(self.graph.n_verts):
    #                 R = np.nonzero(self.graph.mat[label][vertex])[0]
    #                 if len(R) > 1:
    #                     fold_edges = [(vertex, int(x), label) for x in R]
    #                     self.glue(
    #                         [int(x) for x in R],
    #                         merge_at="mean",
    #                         fold_edges=fold_edges,
    #                         flash_phase=True,
    #                     )
    #                     fold_found = True
    #                     break
    #                 R = np.nonzero(self.graph.mat[label][:, vertex])[0]
    #                 if len(R) > 1:
    #                     fold_edges = [(int(x), vertex, label) for x in R]
    #                     self.glue(
    #                         [int(x) for x in R],
    #                         merge_at="mean",
    #                         fold_edges=fold_edges,
    #                         flash_phase=True,
    #                     )
    #                     fold_found = True
    #                     break
    #             if fold_found:
    #                 break 
    #         if not fold_found:
    #             return

    # -- camera ----------------------------------------------------------

    def fit_camera(
        self,
        *,
        run_time: float = 0.6,
        margin: float = 1.3,
        min_width: float = 8.0,
        zoom_out_trigger: float = 1.10,
        zoom_in_trigger: float = 0.60,
        recentre_trigger: float = 0.40,
    ) -> None:
        """
        Smoothly move the camera so the graph fits, respecting hysteresis
        in both directions.

        The camera reacts only when the graph has changed enough to matter:

        * Zoom out when the graph needs more than ``zoom_out_trigger``
        times the current frame width.
        * Zoom in when the graph fits in less than ``zoom_in_trigger``
        times the current frame width.
        * Between those two ratios, leave the camera alone.  This is the
        dead band where small growth and shrinkage are ignored.

        The defaults make zoom-in much more reluctant than zoom-out
        (0.60 vs 1.10), so the camera settles at a width and stays there
        until the graph genuinely outgrows it or genuinely shrinks into
        a small corner of it.
        """
        if not self.layout.positions:
            return

        pts = np.array(list(self.layout.positions.values()))
        centre = np.mean(pts, axis=0)
        radius = float(np.max(np.linalg.norm(pts[:, :2] - centre[:2], axis=1)))
        target_width = max(2.0 * radius * margin, min_width)

        current_width = self.scene.camera.frame.width
        current_centre = self.scene.camera.frame.get_center()

        ratio = target_width / current_width

        if ratio > zoom_out_trigger:
            new_width = target_width
        elif ratio < zoom_in_trigger:
            new_width = target_width
        else:
            new_width = None       # dead band: no zoom change

        needs_recentre = (
            np.linalg.norm(centre[:2] - current_centre[:2])
            > current_width * recentre_trigger
        )

        if new_width is None and not needs_recentre:
            return

        frame = self.scene.camera.frame
        if new_width is None:
            anim = frame.animate.move_to(centre)
        else:
            anim = frame.animate.move_to(centre).set_width(new_width)

        self.scene.play(anim, run_time=run_time, rate_func=smooth,
)
    
class LiveScene(MovingCameraScene):
    """
    Subclass and override ``steps`` to yield callables taking the
    engine as their only argument.

    Each yielded callable is executed in order; each should call one
    engine method that produces an animation (add_edge, glue, fold,
    ...).
    """

    edge_length: float = 1.2
    label_policy: str = "all"
    initial_labels: list[str] = ["a", "b"]
    run_time: float = 0.6
    fit_after_each: bool = True

    def make_initial_graph(self) -> Graph:
        return Graph(self.initial_labels)

    def steps(self, engine: LiveGraphEngine):
        raise NotImplementedError

    def construct(self) -> None:
        G = self.make_initial_graph()
        engine = LiveGraphEngine(
            self, G,
            edge_length=self.edge_length,
            label_policy=self.label_policy,
            run_time=self.run_time,
        )
        engine.install()
        self.wait(0.3)

        for step in self.steps(engine):
            step(engine)
            if self.fit_after_each:
                engine.fit_camera()
            self.wait(0.2)


class TestLiveGraph(MovingCameraScene):

    def construct(self):

        G = Graph(["a", "b"])

        engine = LiveGraphEngine(
            self,
            G,
            edge_length=1.2,
            label_policy="all",
            run_time=0.7,
        )

        engine.install()

        self.wait(0.5)

        # ---------------------------------
        # Test 1: Add an edge
        # ---------------------------------

        G.add_edge(0, -1, "a")

        self.wait(0.5)

        # ---------------------------------
        # Test 2: Add another edge
        # ---------------------------------

        G.add_edge(0, -1, "a")

        self.wait(0.5)

        # ---------------------------------
        # Test 3: Fold
        # ---------------------------------

        G.fold()

        self.wait(0.5)

        # ---------------------------------
        # Test 4: Add disconnected edge
        # ---------------------------------

        G.add_edge(-1, -1, "b")

        self.wait(0.5)

        # ---------------------------------
        # Test 5: Wedge another graph
        # ---------------------------------

        H = Graph(["c"])

        H.add_edge(0, -1, "c")
        H.add_edge(1, -1, "c")

        G.Wedge(H, 0, 0)

        self.wait(1)