"""
manim_relax.py

Smooth animation of Stallings graphs, driven by a relaxing layout.

How it works
------------
State, not snapshots.
    Every vertex has a permanent id (a "vid") that survives the
    renumbering ``Graph`` does after each glue. Vertex positions live in a
    :class:`StressLayout`. Each edge is an :class:`EdgeView` holding a few
    numbers that describe its drawing (bend, loop direction, growth,
    opacity, highlight, label direction).

One clock.
    A single updater, :meth:`RelaxedGraphEngine._tick`, runs every frame.
    It moves the layout one step towards the Kamada-Kawai-like optimum,
    eases every animated number towards its target, redraws everything
    from the current state and moves the camera. Nothing is set
    abruptly: the observer hooks only change *targets* (topology, folds,
    lanes, highlights) and then wait while the clock does the animating.

Layout = stress majorization.
    Kamada-Kawai treats the graph as a system of springs: one spring
    between *every* pair of vertices, whose rest length is their graph
    distance and whose stiffness is 1 / distance^2. It places vertices
    where the total spring energy (the "stress") is lowest. We minimise
    the same energy with SMACOF, taking one damped step per frame, so the
    drawing *flows* into the optimum instead of jumping to it. After a
    change the springs cross-fade from old to new, so motion starts gently.

Folding.
    The folded vertices are pulled to a meeting point one edge length
    from the vertex their fold edges share, so they swing around it. The
    other vertices are held back (``fold_stillness``) so the fold stands
    out; they catch up during the following steps.

Edge shapes.
    Kamada-Kawai only positions vertices; it draws straight edges. Edge
    shapes here follow three rules:

    * Lanes: the k edges joining the same two vertices are spread
      symmetrically, offsets (i - (k-1)/2) * lane_gap, so an a-edge and
      its reverse form a symmetric lens. All other edges are straight.
    * Loops point into free space: each loop is a point on a circle
      around its vertex, pushed away by the vertex's other edges and
      loops, so loops settle in the widest free directions.
    * An edge whose two endpoints are being folded together turns
      gradually into a loop as its length shrinks. It bulges to the
      side it already curves towards, so parallel edges become loops
      facing in different directions.

Highlights.
    Edges are grey; labels carry the generator colours. A highlight is a
    coloured copy of (part of) the edge drawn on top of it: green while
    an edge is added, red while edges are folded together. A relator
    walk is drawn thick, led by a glowing dot; once the loop closes,
    grey "chases" the thick highlight around it, back to normal width.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from manim import (
    BLUE_C, GOLD_C, GREEN, GREEN_C, GREEN_E, GREY, MAROON_C, PINK, PURPLE_B,
    RED, RED_C, TEAL_C, WHITE, YELLOW, Dot, ManimColor, Scene, Text, VGroup,
    VMobject, interpolate_color,
)

from stallings_amalgams.graph import Graph

TAU = 2.0 * math.pi
LABEL_COLOURS = [BLUE_C, RED_C, GREEN_C, GOLD_C, PURPLE_B, TEAL_C, MAROON_C, PINK]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def approach(current, target, rate: float, dt: float):
    """Move ``current`` towards ``target`` exponentially; frame-rate independent."""
    return current + (target - current) * (1.0 - math.exp(-rate * dt))


def wrap(angle: float) -> float:
    """The same angle, in [-pi, pi)."""
    return (angle + math.pi) % TAU - math.pi


def unit(angle: float) -> np.ndarray:
    return np.array([math.cos(angle), math.sin(angle)])


def angle_of(v: np.ndarray) -> float:
    return math.atan2(v[1], v[0])


def left_normal(v: np.ndarray) -> np.ndarray:
    return np.array([-v[1], v[0]])


def normalized(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.array([1.0, 0.0]) if fallback is None else fallback
    return v / n


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def to3d(p: np.ndarray) -> np.ndarray:
    return np.array([p[0], p[1], 0.0])


def rgb(colour) -> np.ndarray:
    return np.array(ManimColor(colour).to_rgb())


def widest_gap(angles: Iterable[float], default: float) -> float:
    """Middle of the largest gap between the given directions."""
    a = sorted(x % TAU for x in angles)
    if not a:
        return default
    gaps = [((a[(i + 1) % len(a)] - a[i]) % TAU) or TAU for i in range(len(a))]
    i = int(np.argmax(gaps))
    return a[i] + gaps[i] / 2.0


# -- cubic Bezier curves, given as a (4, 2) array of control points --------

def bezier_point(P: np.ndarray, t: float) -> np.ndarray:
    s = 1.0 - t
    return s**3 * P[0] + 3 * s**2 * t * P[1] + 3 * s * t**2 * P[2] + t**3 * P[3]


def bezier_tangent(P: np.ndarray, t: float) -> np.ndarray:
    s = 1.0 - t
    return 3 * s**2 * (P[1] - P[0]) + 6 * s * t * (P[2] - P[1]) + 3 * t**2 * (P[3] - P[2])


def bezier_prefix(P: np.ndarray, t: float) -> np.ndarray:
    """The part of the curve with parameter in [0, t] (de Casteljau)."""
    a, b, c = P[0] + t * (P[1] - P[0]), P[1] + t * (P[2] - P[1]), P[2] + t * (P[3] - P[2])
    d, e = a + t * (b - a), b + t * (c - b)
    return np.array([P[0], a, d, d + t * (e - d)])


def bezier_segment(P: np.ndarray, a: float, b: float) -> np.ndarray:
    """The part of the curve with parameter in [a, b]."""
    head = bezier_prefix(P, b)
    if a <= 0.0 or b <= 1e-9:
        return head
    return bezier_prefix(head[::-1], 1.0 - a / b)[::-1]


def chord_controls(p: np.ndarray, q: np.ndarray, offset: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Inner control points of an edge p -> q whose middle is pushed
    ``offset`` units to the left of the direction p -> q.
    (Both controls move by h; the curve's middle moves by 3h/4.)
    """
    d = q - p
    h = offset / 0.75 * normalized(left_normal(d))
    return p + d / 3.0 + h, q - d / 3.0 + h


def loop_controls(
    p: np.ndarray, q: np.ndarray, angle: float, reach: float, spread: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inner control points of a teardrop loop pointing in direction
    ``angle`` whose tip is ``reach`` away. Normally p == q; while two
    vertices are being folded they differ slightly.
    """
    size = reach / (0.75 * math.cos(spread))
    return p + size * unit(angle - spread), q + size * unit(angle + spread)


# ---------------------------------------------------------------------------
# Graph distances and stress majorization
# ---------------------------------------------------------------------------

def hop_distances(
    n: int,
    edges: Iterable[tuple[int, int]],
    groups: Iterable[Iterable[int]] = (),
    shortcuts: Iterable[tuple[int, int, float]] = (),
) -> np.ndarray:
    """
    Number of edges on a shortest path between every two vertices.

    The vertices of each group count as a single vertex (distance 0
    between them). This is the graph as it will look once each group has
    been glued. Each shortcut (a, b, length) is an extra edge of the given
    length, e.g. the part of a relator walk still to be drawn.
    Unreachable pairs get ``inf``.
    """
    rep = list(range(n))
    for group in groups:
        group = list(group)
        for x in group:
            rep[x] = min(group)

    classes = sorted(set(rep))
    index = {c: k for k, c in enumerate(classes)}
    nbrs: list[set[int]] = [set() for _ in classes]
    for u, v in edges:
        a, b = index[rep[u]], index[rep[v]]
        if a != b:
            nbrs[a].add(b)
            nbrs[b].add(a)

    C = np.full((len(classes), len(classes)), np.inf)
    for s in range(len(classes)):
        C[s, s] = 0
        queue = deque([s])
        while queue:
            x = queue.popleft()
            for y in nbrs[x]:
                if C[s, y] == np.inf:
                    C[s, y] = C[s, x] + 1
                    queue.append(y)

    # Shortest paths use each extra edge at most once, so one update per edge is exact.
    for a, b, length in shortcuts:
        a, b = index[rep[a]], index[rep[b]]
        via_ab = C[:, [a]] + length + C[[b], :]
        via_ba = C[:, [b]] + length + C[[a], :]
        C = np.minimum(C, np.minimum(via_ab, via_ba))

    cls = np.array([index[r] for r in rep], dtype=int)
    return C[np.ix_(cls, cls)]


def stress_weights(
    hops: np.ndarray,
    edge_length: float,
    *,
    component_weight: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Target distances D and weights W of the stress energy
    sum_{i<j} W_ij (|x_i - x_j| - D_ij)^2.

    * Connected pairs: D = edge_length * hops, W = D^-2 (Kamada-Kawai).
    * Pairs being folded together (hops == 0): no spring here; a
      :class:`Fold` pulls them to their meeting point instead.
    * Different components: a weak spring keeping them a little apart.
    """
    D = hops * edge_length
    connected = np.isfinite(D) & (D > 0)
    apart = ~np.isfinite(D)

    far = (D[connected].max() if connected.any() else edge_length) + 2 * edge_length
    W = np.zeros_like(D)
    W[connected] = D[connected] ** -2.0
    W[apart] = component_weight / far**2
    D = np.where(apart, far, D)
    return D, W


def smacof_target(X: np.ndarray, D: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    One localized stress-majorization step: every vertex goes to the
    weighted average of the places the other vertices want it to be,

        x_i <- sum_j W_ij (x_j + D_ij * unit(x_i - x_j)) / sum_j W_ij.

    Returns the new positions and the total weights sum_j W_ij.
    """
    n = len(X)
    diff = X[:, None, :] - X[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    coincident = (dist < 1e-9) & ~np.eye(n, dtype=bool)
    dist[dist < 1e-9] = 1.0
    direction = diff / dist[..., None]
    # Vertices on top of each other: separate them in a fixed,
    # antisymmetric direction, so the result does not depend on noise.
    for i, j in np.argwhere(coincident):
        direction[i, j] = unit(2.39996 * (i + j)) * (1.0 if i < j else -1.0)

    wanted = X[None, :, :] + D[..., None] * direction
    total = W.sum(axis=1)
    target = (W[..., None] * wanted).sum(axis=1) / np.maximum(total, 1e-12)[:, None]
    return np.where(total[:, None] > 0, target, X), total


def stress(X: np.ndarray, D: np.ndarray, W: np.ndarray) -> float:
    """The Kamada-Kawai energy sum_{i<j} W_ij (|x_i - x_j| - D_ij)^2."""
    dist = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    return float((W * (dist - D) ** 2).sum() / 2)


def classical_mds(D: np.ndarray) -> np.ndarray:
    """Positions whose distances best match D in the least-squares sense (Torgerson)."""
    n = len(D)
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (D**2) @ J
    values, vectors = np.linalg.eigh(B)
    top = np.argsort(values)[::-1][:2]
    X = vectors[:, top] * np.sqrt(np.maximum(values[top], 1e-9))
    return X + 1e-3 * np.column_stack([np.cos(np.arange(n)), np.sin(np.arange(n))])


def relaxed_shape(
    hops: np.ndarray,
    edge_length: float,
    iterations: int = 400,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    """
    Stress-minimising layout, like nx.kamada_kawai_layout. Without
    ``initial`` it tries a circle and classical MDS as starting points
    and keeps the result with the lowest stress.
    """
    n = len(hops)
    if n == 1:
        return np.zeros((1, 2))
    D, W = stress_weights(hops, edge_length)

    if initial is None:
        angles = TAU * np.arange(n) / n
        radius = max(edge_length * n / TAU, edge_length / 2)
        circle = radius * np.column_stack([np.cos(angles), np.sin(angles)])
        starts = [circle, classical_mds(D)]
    else:
        starts = [initial]

    best, best_stress = starts[0], math.inf
    for X in starts:
        for _ in range(iterations):
            X, _ = smacof_target(X, D, W)
        if stress(X, D, W) < best_stress:
            best, best_stress = X, stress(X, D, W)
    return best - best.mean(axis=0)


def align(X: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Rotate, reflect and shift X to lie as close as possible to ``reference`` (Procrustes)."""
    a, b = reference.mean(axis=0), X.mean(axis=0)
    U, _, Vt = np.linalg.svd((X - b).T @ (reference - a))
    return (X - b) @ (U @ Vt) + a


def label_step(
    labels: np.ndarray,
    usual: np.ndarray,
    anchors: np.ndarray,
    curves: list[np.ndarray],
    vertices: np.ndarray,
    gap: float,
    spacing: float,
    clearance: float,
) -> np.ndarray:
    """
    One step of stress majorization (the method of the vertex layout)
    for label positions, on these wished-for distances:

        label i  <->  its usual spot (right of its arrow) = 0          (weakly)
        label i  <->  its anchor (the arrow of its edge)  = gap
        label i  <->  any other label                     >= spacing
        label i  <->  points of its own edge              >= gap
        label i  <->  other edges and the vertices        >= clearance

    The "at least" terms only act while they are violated, so a label
    with nothing too near sits at its usual spot. ``curves[i]`` are
    sample points along the edge of label i. The step moves every label
    to the weighted average of the spots that would satisfy each of its
    terms (the SMACOF update); repeated, it settles into a low-stress
    placement.
    """
    X = labels
    n = len(X)
    new = np.empty_like(X)
    for i in range(n):
        spots, weights = [usual[i]], [1.5]

        def want(points: np.ndarray, distance: float, weight: float, at_least: bool) -> None:
            away = X[i] - points
            d = np.linalg.norm(away, axis=1)
            active = d < distance if at_least else np.ones(len(points), dtype=bool)
            for point, a, length in zip(points[active], away[active], d[active]):
                direction = a / length if length > 1e-9 else np.array([1.0, 0.0])
                spots.append(point + distance * direction)
                weights.append(weight)

        others = np.concatenate([vertices] + [curves[j] for j in range(n) if j != i])
        want(anchors[i:i + 1], gap, 1.0, at_least=False)
        want(np.delete(X, i, axis=0), spacing, 4.0, at_least=True)
        want(curves[i], gap, 2.0, at_least=True)
        want(others, clearance, 1.0, at_least=True)
        w = np.array(weights)[:, None]
        new[i] = np.sum(w * np.array(spots), axis=0) / np.sum(w)
    return new


@dataclass
class Fold:
    """
    Vertices (vids) being folded together, and where they meet.

    * ``centre`` is None: they meet at their average position.
    * ``angle`` is None: they meet at the centre vertex itself.
    * otherwise they meet one edge length from ``centre`` in direction
      ``angle``, so they swing around the centre instead of colliding
      with it.

    ``hold_others`` asks the layout to hold the other vertices back.
    """

    members: list[int]
    centre: int | None = None
    angle: float | None = None
    hold_others: bool = False


class StressLayout:
    """
    Vertex positions that relax continuously towards minimal stress.

    ``rate`` is how fast (per second) each vertex closes the gap to its
    SMACOF target; ``fold_pull`` is the strength of the pull towards a
    fold's meeting point. When the graph changes, the spring targets
    cross-fade from the old to the new ones over ``blend_time`` seconds,
    so motion always starts gently. During a fold that holds the others,
    the vertices not being folded move only ``1 - fold_stillness`` as
    fast (this too fades in and out).
    """

    def __init__(
        self,
        edge_length: float,
        *,
        rate: float = 4.0,
        fold_pull: float = 3.0,
        fold_stillness: float = 0.85,
        blend_time: float = 0.5,
        substep: float = 1 / 60,
    ):
        self.edge_length = edge_length
        self.rate = rate
        self.fold_pull = fold_pull / edge_length**2
        self.fold_stillness = fold_stillness
        self.blend_time = blend_time
        self.substep = substep
        self.pos: dict[int, np.ndarray] = {}
        self.order: list[int] = []
        self.folds: list[Fold] = []
        self.guide: dict[int, np.ndarray] = {}   # optional positions to glide towards
        self.speed = 0.0                         # fastest vertex, edge lengths per second
        self.vertex_speed: dict[int, float] = {}
        self._stillness = 0.0
        self._old = self._new = (np.zeros((0, 0)), np.zeros((0, 0)))
        self._age = 0.0
        self._guide_age = 0.0

    def set_problem(self, order: list[int], hops: np.ndarray, folds: list[Fold]) -> None:
        """New graph distances (as hop counts, in vid ``order``) and folds."""
        D_now, W_now, _ = self._blended()
        previous = {vid: i for i, vid in enumerate(self.order)}
        new_D, new_W = stress_weights(hops, self.edge_length)

        # Start the cross-fade from the springs in use right now. A new
        # vertex has no springs yet: its springs start at their current
        # length, so it begins at rest.
        X = np.array([self.pos[v] for v in order])
        old_D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
        old_W = new_W.copy()
        known = [(i, previous[v]) for i, v in enumerate(order) if v in previous]
        if known:
            new_idx, old_idx = map(np.array, zip(*known))
            old_D[np.ix_(new_idx, new_idx)] = D_now[np.ix_(old_idx, old_idx)]
            old_W[np.ix_(new_idx, new_idx)] = W_now[np.ix_(old_idx, old_idx)]

        self.order = list(order)
        self.folds = list(folds)
        self._old, self._new = (old_D, old_W), (new_D, new_W)
        self._age = 0.0

    def current_stress(self) -> float:
        X = np.array([self.pos[v] for v in self.order])
        D, W, _ = self._blended()
        return stress(X, D, W)

    def glide_to(self, targets: dict[int, np.ndarray]) -> None:
        """Pull the vertices (softly, ramping up) towards ``targets``."""
        self.guide = dict(targets)
        self._guide_age = 0.0

    def _blended(self) -> tuple[np.ndarray, np.ndarray, float]:
        b = smoothstep(self._age / self.blend_time)
        (D0, W0), (D1, W1) = self._old, self._new
        return D0 + b * (D1 - D0), W0 + b * (W1 - W0), b

    def _meeting_point(self, fold: Fold, X: np.ndarray, index: dict[int, int]) -> np.ndarray:
        if fold.centre is None or fold.centre not in index:
            return X[[index[v] for v in fold.members if v in index]].mean(axis=0)
        c = X[index[fold.centre]]
        return c if fold.angle is None else c + self.edge_length * unit(fold.angle)

    def _pull(self, target, total, i, goal, weight) -> None:
        """Make vertex i's target the weighted average of its target and ``goal``."""
        target[i] = (total[i] * target[i] + weight * goal) / (total[i] + weight)

    def step(self, dt: float) -> None:
        if dt <= 0 or len(self.order) < 2:
            self.speed = 0.0
            return
        self._age += dt
        self._guide_age += dt
        D, W, b = self._blended()
        index = {vid: i for i, vid in enumerate(self.order)}
        fold_pull = self.fold_pull * b
        guide_pull = 3 * self.fold_pull * smoothstep(self._guide_age / self.blend_time)

        holding = any(f.hold_others for f in self.folds)
        self._stillness = approach(self._stillness, self.fold_stillness if holding else 0.0, 6.0, dt)
        mobility = np.full(len(self.order), 1.0 - self._stillness)
        for fold in self.folds:
            mobility[[index[v] for v in fold.members if v in index]] = 1.0

        X0 = np.array([self.pos[v] for v in self.order])
        X = X0.copy()
        n_sub = min(600, max(1, math.ceil(dt / self.substep)))
        alpha = 1.0 - math.exp(-self.rate * dt / n_sub)
        for _ in range(n_sub):
            target, total = smacof_target(X, D, W)
            for fold in self.folds:
                meet = self._meeting_point(fold, X, index)
                for v in fold.members:
                    if v in index:
                        self._pull(target, total, index[v], meet, fold_pull)
            for v, goal in self.guide.items():
                if v in index:
                    self._pull(target, total, index[v], goal, guide_pull)
            X += alpha * mobility[:, None] * (target - X)

        moved = np.linalg.norm(X - X0, axis=1) / dt / self.edge_length
        for v, x, m in zip(self.order, X, moved):
            self.pos[v] = x
            self.vertex_speed[v] = float(m)
        self.speed = float(moved.max())


# ---------------------------------------------------------------------------
# Visual state
# ---------------------------------------------------------------------------

@dataclass
class VertexView:
    dot: Dot
    opacity: float = 0.0
    opacity_target: float = 1.0


@dataclass
class EdgeView:
    """An edge u --label--> v (u, v are vids) and the state of its drawing."""

    u: int
    v: int
    label: str
    curve: VMobject                # the grey edge
    glow_curve: VMobject           # coloured highlight drawn on top
    tip: VMobject
    text: Text | None

    # growth and fading
    grow: float = 1.0              # drawn fraction of the curve
    grow_time: float = 0.4
    reverse: bool = False          # drawn (and chased) from v to u
    opacity: float = 0.0
    opacity_target: float = 1.0
    dying: bool = False
    merge_into: "EdgeView | None" = None   # a duplicate takes this edge's shape, then fades
    age: float = 0.0

    # shape
    bend: float = 0.0              # lane offset in edge lengths, measured to the left of
    bend_target: float = 0.0       # the canonical direction (smaller vid -> larger vid)
    fold_bend: tuple[float, float] | None = None  # (from, to): bend follows the fold's progress
    loop_angle: float = 0.0        # direction of the loop (also used while collapsing)
    collapsing: bool = False       # endpoints are being folded together
    collapse_side: float = 1.0     # side to bulge to while collapsing, if not bent

    # label
    label_home: np.ndarray | None = None           # usual position, relative to the arrow
    label_offset: np.ndarray | None = None         # free position (from the arrow), while spread out

    # highlight
    glow: float = 0.0              # strength, 0..1
    glow_target: float = 0.0
    glow_rgb: np.ndarray = field(default_factory=lambda: np.ones(3))
    glow_rgb_target: np.ndarray = field(default_factory=lambda: np.ones(3))
    release: str | None = None     # when to fade: "settled" or "glue"
    chase_start: float | None = None
    chase_time: float = 0.0
    front: float = 0.0             # part of the edge (from where it was drawn) back to grey
    thickness: float = 1.0         # width of the highlight, in stroke widths

    controls: np.ndarray = field(default_factory=lambda: np.zeros((4, 2)))

    @property
    def key(self) -> tuple[int, int, str]:
        return (self.u, self.v, self.label)

    @property
    def is_loop(self) -> bool:
        return self.u == self.v

    def along(self, s: float) -> float:
        """Curve parameter at fraction ``s`` of the way from where the edge was drawn."""
        return 1.0 - s if self.reverse else s


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------

class RelaxedGraphEngine:
    """
    Graph observer that animates a Stallings graph with a relaxing layout.

    Usage::

        engine = RelaxedGraphEngine(scene, G)
        engine.install()          # draws G and becomes G.observer
        G.add_edge(0, -1, "a")    # every change is animated
        G.fold()
        engine.settle()           # wait until the drawing is at rest

    The scene should be a ``MovingCameraScene`` if ``auto_camera`` is on.
    Relators traced between ``before_relator`` and ``after_relator``
    hooks (see ``groups.get_Cayley_traced``) are drawn in
    ``relator_colour``, in a time set by ``relator_time``.
    """

    def __init__(
        self,
        scene: Scene,
        graph: Graph,
        *,
        edge_length: float = 1.5,
        vertex_radius: float = 0.07,
        stroke_width: float = 3.0,
        font_size: float = 22,
        label_gap: float = 0.13,         # distance of a label from its edge, in edge lengths
        label_spacing: float = 0.2,      # labels closer than this are spread out at the end
        label_clearance: float = 0.16,   # ... and kept this far from other edges and vertices
        show_labels: bool = True,
        edge_colour=GREY,
        label_colours: dict[str, object] | None = None,
        grow_colour=GREEN_E,               # edges being added
        relator_colour=GREEN,          # relator loops being traced
        fold_colour=RED,                 # edges being folded together
        lane_gap: float = 0.28,          # distance between parallel edges, in edge lengths
        loop_reach: float = 0.5,         # length of loops, in edge lengths
        loop_spread: float = 0.55,       # half-width of loops (radians)
        step_time: float = 0.45,         # pause after adding an edge
        grow_time: float = 0.4,          # time to draw an added edge
        min_rel_time: float = 0.6,       # time to trace a relator of length 1 ...
        max_rel_time: float = 2,      # ... rising towards this for long relators
        relator_hold: float = 0.15,      # the closed loop stays highlighted this long
        trace_thickness: float = 1.7,    # relator edges are higlighted this many times thicker
        glow_dot_radius: float = 0.07,   # the dot leading a relator walk (0: no dot)
        wedge_time: float = 0.2,         # pause after a wedge appears
        min_fold_time: float = 0.35,     # every fold shows its highlight at least this long
        fold_time_limit: float = 1,    # longest a single fold may take
        fold_stillness: float = 0.65,    # 0: others move freely while folding, 1: frozen
        layout_rate: float = 4.0,
        auto_camera: bool = True,
        min_frame_width: float = 7.0,
        record: bool = False,            # keep per-frame motion statistics
    ):
        self.scene = scene
        self.graph = graph
        self.L = edge_length
        self.vertex_radius = vertex_radius
        self.stroke_width = stroke_width
        self.font_size = font_size
        self.label_gap = label_gap * edge_length
        self.label_spacing = label_spacing * edge_length
        self.label_clearance = label_clearance * edge_length
        self.show_labels = show_labels
        self.edge_colour = edge_colour
        self.label_colours = dict(label_colours or {})
        self.grow_colour = grow_colour
        self.relator_colour = relator_colour
        self.fold_colour = fold_colour
        self.lane_gap = lane_gap
        self.loop_reach = loop_reach * edge_length
        self.loop_spread = loop_spread
        self.step_time = step_time
        self.grow_time = grow_time
        if not max_rel_time > min_rel_time > 0:
            raise ValueError("need max_rel_time > min_rel_time > 0")
        self.min_rel_time = min_rel_time
        self.max_rel_time = max_rel_time
        self.relator_hold = relator_hold
        self.trace_thickness = trace_thickness
        self.wedge_time = wedge_time
        self.min_fold_time = min_fold_time
        self.fold_time_limit = fold_time_limit
        self.auto_camera = auto_camera
        self.min_frame_width = min_frame_width

        self.layout = StressLayout(edge_length, rate=layout_rate, fold_stillness=fold_stillness)
        self.vids: list[int] = []            # graph index -> vid
        self.vertices: dict[int, VertexView] = {}
        self.edges: list[EdgeView] = []
        self.folds: list[Fold] = []          # vertices being folded together
        self._next_vid = 0
        self._distances_dirty = True
        self._glue: tuple[list[int], list[int]] | None = None  # (indices, vids)
        self._wedge_n1: int | None = None
        self._walk: dict | None = None                         # where the walk is
        self._fold_group: list[int] | None = None              # vertices being folded
        self._fold_start_spread = 1.0
        self._fold_progress = 0.0                              # 0 at the start, 1 when they meet
        self.spread_labels = False      # labels relax apart (settle turns this on)
        self._label_speed = 0.0
        self._shapes: dict[tuple, np.ndarray] = {}
        self._time = 0.0

        # The glowing dot at the head of a relator walk: a bright core in
        # soft halos of the relator colour.
        self.glow_dot = VGroup(*(
            Dot(radius=glow_dot_radius * scale, color=colour, fill_opacity=strength, stroke_width=0)
            for scale, colour, strength in (
                (3.0, relator_colour, 0.12),
                (2.0, relator_colour, 0.25),
                (1.4, relator_colour, 0.5),
                (1.0, interpolate_color(ManimColor(relator_colour), WHITE, 0.6), 1.0),
            )
        ))
        self._glow_dot_strengths = [d.get_fill_opacity() for d in self.glow_dot]
        self._glow_dot_edge: EdgeView | None = None    # the edge it is drawing
        self._glow_dot_opacity = 0.0
        self._glow_dot_target = 0.0

        # Draw order: edges, highlights, arrow tips, labels, vertices, glow dot.
        self._edge_layer, self._glow_layer, self._tip_layer = VGroup(), VGroup(), VGroup()
        self._text_layer, self._dot_layer = VGroup(), VGroup()
        self.view = VGroup(
            self._edge_layer, self._glow_layer, self._tip_layer, self._text_layer, self._dot_layer
        )
        if glow_dot_radius > 0:
            self.view.add(self.glow_dot)

        self.record = record
        self.frames: list[dict] = []
        self._last_controls: dict[int, np.ndarray] = {}
        self._last_pos: dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def install(self) -> None:
        """Draw the current graph (no animation) and start observing it."""
        n = self.graph.n_verts
        self.vids = [self._new_vid() for _ in range(n)]
        shape = relaxed_shape(self._hops(), self.L)
        for vid, p in zip(self.vids, shape):
            self.layout.pos[vid] = p
        self._topology_changed(appear="instant")
        for view in self.vertices.values():
            view.opacity = 1.0

        self.graph.observer = self
        self.scene.add(self.view)
        self.view.add_updater(lambda _mob, dt: self._tick(dt))
        self._tick(0.0)
        self._follow_camera(dt=None)

    @property
    def time(self) -> float:
        """Seconds of animation since ``install`` (rendering time does not count)."""
        return self._time

    def settle(self, max_time: float = 4.0, tolerance: float = 0.02, untangle: bool = True) -> None:
        """
        Let the drawing relax until it is (almost) at rest, untangling it if
        that helps. Meanwhile the labels spread out (see ``label_step``),
        so that at the end no two are too close.
        """
        self.spread_labels = self.show_labels
        self.scene.wait(0.2)
        self.scene.wait_until(lambda: self._at_rest(tolerance), max_time=max_time)
        if untangle and self.untangle():
            self.scene.wait(0.2)
            self.scene.wait_until(lambda: self.layout.speed < tolerance, max_time=max_time)
        if self.spread_labels:
            self.scene.wait_until(lambda: self._label_speed < 0.05 * self.L, max_time=2.0)

    def _label_targets(self) -> dict[int, np.ndarray]:
        """Where each label wants to be (relative to its arrow), one label_step on."""
        shown = [e for e in self.edges
                 if e.text is not None and not e.dying and e.grow >= 1.0 and e.label_home is not None]
        if not shown:
            return {}
        anchors = np.array([bezier_point(e.controls, 0.5) for e in shown])
        labels = anchors + np.array([self._label_offset(e) for e in shown])
        usual = anchors + np.array([e.label_home for e in shown])
        along = np.append(np.linspace(0.05, 0.95, 10), 0.5)      # 0.5: the arrow
        curves = [np.array([bezier_point(e.controls, t) for t in along]) for e in shown]
        vertices = np.array([self.layout.pos[v] for v in self.vertices])
        targets = label_step(labels, usual, anchors, curves, vertices,
                             self.label_gap, self.label_spacing, self.label_clearance)
        return {id(e): spot - anchor for e, spot, anchor in zip(shown, targets, anchors)}

    def _label_offset(self, e: EdgeView) -> np.ndarray:
        """Where the label of ``e`` is drawn, relative to its arrow."""
        return e.label_offset if e.label_offset is not None else e.label_home

    def _at_rest(self, tolerance: float) -> bool:
        """Vertices (almost) still, and no edge still fading or merging."""
        return self.layout.speed < tolerance and not any(e.dying for e in self.edges)

    def untangle(self, improvement: float = 0.9, max_time: float = 3.0) -> bool:
        """
        The relaxation only finds a *nearby* low-stress layout, which can
        be twisted. Compute fresh layouts from scratch; if one has clearly
        lower stress, glide the drawing to it (rotated and reflected to
        move as little as possible) and return True.
        """
        if len(self.vids) < 3:
            return False
        hops = self._hops()
        fresh = relaxed_shape(hops, self.L)
        if self.layout.current_stress() * improvement <= stress(fresh, *stress_weights(hops, self.L)):
            return False
        current = np.array([self.layout.pos[v] for v in self.vids])
        self.layout.glide_to(dict(zip(self.vids, align(fresh, current))))
        self.scene.wait_until(
            lambda: max(np.linalg.norm(self.layout.pos[v] - g) for v, g in self.layout.guide.items())
            < 0.03 * self.L,
            max_time=max_time,
        )
        self.layout.guide = {}
        return True

    # ------------------------------------------------------------------
    # Graph observer hooks
    # ------------------------------------------------------------------

    def before_add_edge(self, u: int, v: int, label: str) -> None:
        pass

    def after_add_edge(self, u: int, v: int, label: str, new_vertices: tuple[int, ...]) -> None:
        self._match_vertex_count(self.graph.n_verts - len(new_vertices))
        for _ in new_vertices:
            self.vids.append(self._new_vid())

        if len(new_vertices) == 1:
            # Sprout the new vertex out of its neighbour, into free space
            # (or, on a relator walk, turning towards a regular polygon).
            new = new_vertices[0]
            parent = self.vids[v if new == u else u]
            if self._walk is not None:
                direction, reach = unit(self._walk_heading(parent)), 0.5
            else:
                direction, reach = unit(self._free_direction(parent)), 0.25
            self.layout.pos[self.vids[new]] = self.layout.pos[parent] + reach * self.L * direction
        if self._walk is not None:
            self._walk["left"] -= 1
            if len(new_vertices) == 1:
                self._walk["previous"], self._walk["end"] = self._walk["end"], self.vids[new_vertices[0]]
        elif len(new_vertices) == 2:
            # A new component: start it to the right of the drawing.
            start = self._free_spot()
            self.layout.pos[self.vids[u]] = start
            self.layout.pos[self.vids[v]] = start + np.array([0.25 * self.L, 0.0])

        walk = self._walk
        for e in self._topology_changed(appear="grow"):
            e.reverse = label.endswith("^-1")   # drawn from where the walk starts
            if walk is not None:
                # Edge i of k: drawn in [i, i+1] * T/k after the walk starts.
                # Grey sets off once the dot is halfway round (plus the hold)
                # and goes twice as fast, so it reaches each edge in turn.
                i = walk["k"] - walk["left"] - 1
                e.grow_time = walk["edge_time"]
                self._highlight(e, self.relator_colour, instant=True)
                e.thickness = self.trace_thickness
                e.chase_time = walk["edge_time"] / 2
                e.chase_start = walk["chase_start"] + i * e.chase_time
                self._glow_dot_edge, self._glow_dot_target = e, 1.0
            else:
                e.grow_time = self.grow_time
                self._highlight(e, self.grow_colour, instant=True, release="settled")
        self.scene.wait(walk["edge_time"] if walk is not None else self.step_time)

    def before_relator(self, vertex: int, word: list[str]) -> None:
        """A relator is about to be traced as a closed walk from ``vertex``."""
        start, k = self.vids[vertex], len(word)
        total = self.relator_time(k)
        self._walk = {
            "start": start, "end": start, "previous": None, "k": k, "left": k,
            "edge_time": total / k,
            "chase_start": self._time + total / 2 + self.relator_hold,
            "chase_end": self._time + total + self.relator_hold,
        }

    def relator_time(self, length: int) -> float:
        """
        Time to trace a relator of the given length:
            y = a - 1 / (x - (1 - 1 / (a - b))),
        with a = max_rel_time, b = min_rel_time. It equals b for a single
        edge and converges towards a as relators get longer, so long relators dont take too long.
        """
        a, b = self.max_rel_time, self.min_rel_time
        return a - 1.0 / (max(length, 1) - (1.0 - 1.0 / (a - b)))

    def _walk_heading(self, parent: int) -> float:
        """
        Direction for the next vertex of a relator walk of length k: turn
        by 2 pi / k from the previous edge, so the walk is drawn as a
        regular polygon. The first edge is chosen so that the polygon
        opens into the free space around the start.
        """
        walk = self._walk
        turn = TAU / walk["k"]
        if walk["previous"] is None:
            return self._free_direction(parent) - (math.pi / 2 - math.pi / walk["k"])
        previous = self.layout.pos[parent] - self.layout.pos[walk["previous"]]
        return angle_of(previous) + turn

    def after_relator(self, vertex: int, word: list[str]) -> None:
        """The relator loop is closed: let the grey finish chasing the green around it."""
        chase_end = self._walk["chase_end"] if self._walk is not None else self._time
        self._walk = None
        self._glow_dot_target = 0.0
        self._distances_dirty = True
        if chase_end > self._time:
            self.scene.wait(chase_end - self._time + 1 / 60)

    def before_Wedge(self, other: Graph, vertex: int, other_vertex: int, vertex_map) -> None:
        self._wedge_n1 = self.graph.n_verts

    def after_wedge_expansion(self, other: Graph, vertex: int, other_vertex: int) -> None:
        """The copy of ``other`` exists, not yet glued: let it unfold out of ``vertex``."""
        n1 = self._wedge_n1 if self._wedge_n1 is not None else self.graph.n_verts - other.n_verts
        self._match_vertex_count(n1)
        new = [self._new_vid() for _ in range(other.n_verts)]
        self.vids.extend(new)

        anchor = self.vids[vertex]
        shape = self._shape_of(other)
        relative = shape - shape[other_vertex]
        centre = relative.mean(axis=0)
        if np.linalg.norm(centre) > 1e-9:
            turn = self._free_direction(anchor) - angle_of(centre)
            c, s = math.cos(turn), math.sin(turn)
            relative = relative @ np.array([[c, s], [-s, c]])

        origin = self.layout.pos[anchor]
        for vid, r in zip(new, relative):
            self.layout.pos[vid] = origin + 0.35 * r   # starts small, then expands

        copy = new[other_vertex]
        self.folds = [Fold([anchor, copy], centre=anchor)]
        self._topology_changed(appear="fade")
        self.vertices[copy].opacity_target = 0.0  # the anchor stands in for it
        self.scene.wait(self.wedge_time)

    def after_Wedge(self, other: Graph, vertex: int, other_vertex: int, vertex_map) -> None:
        self._wedge_n1 = None

    def before_glue(self, vertices: tuple[int, ...], fold_edges, reason: str) -> None:
        indices = sorted(set(int(v) for v in vertices))
        group = [self.vids[i] for i in indices]
        self._glue = (indices, group)
        if reason == "wedge":
            return  # already pulled together by after_wedge_expansion

        by_key = {e.key: e for e in self._live_edges()}
        for a, b, label in fold_edges:
            edge = by_key.get((self.vids[a], self.vids[b], label))
            if edge is not None:
                self._highlight(edge, self.fold_colour, release="glue")

        fold = self._plan_fold(group, fold_edges)

        # Edges between folded vertices will become loops. Unless they
        # already bend, they bulge away from the fold's centre. (Edges
        # that are still fading out take part too, so they do not snap.)
        reference = self.layout.pos[fold.centre] if fold.centre is not None else self._centroid()
        members = set(group)
        for e in self.edges:
            if e.u in members and e.v in members and not e.is_loop:
                e.collapsing = True
                p, q = self.layout.pos[e.u], self.layout.pos[e.v]
                outward = (p + q) / 2 - reference
                e.collapse_side = 1.0 if np.dot(left_normal(q - p), outward) >= 0 else -1.0

        # While folding, every edge bends towards its lane in the folded
        # graph, in step with the fold, so edges that are folded together
        # meet in one shape just as their endpoints meet (and the one that
        # disappears is hidden behind the other).
        survivor = group[0]                   # the vid that after_glue keeps
        at = lambda vid: survivor if vid in members else vid
        for e, bend in self._lane_bends(self._live_edges(), at):
            flipped = (e.u < e.v) != (at(e.u) < at(e.v))
            e.bend_target = -bend if flipped else bend
            e.fold_bend = (e.bend, e.bend_target)
        self._fold_group, self._fold_start_spread = group, max(self._spread(group), 1e-6)
        self._fold_progress = 0.0

        self.folds = [fold]
        self._distances_dirty = True
        self.scene.wait(self.min_fold_time)
        self.scene.wait_until(
            lambda: self._spread(group) < 0.02 * self.L,
            max_time=self.fold_time_limit,
        )

    def after_glue(self, vertex_map: dict[int, int]) -> None:
        if self._glue is None:
            raise RuntimeError("after_glue without before_glue")
        indices, group = self._glue
        self._glue = None
        survivor = self.vids[indices[0]]
        dropped = set(group) - {survivor}

        self.layout.pos[survivor] = np.mean([self.layout.pos[v] for v in group], axis=0)

        new_vids: list[int | None] = [None] * self.graph.n_verts
        for old, vid in enumerate(self.vids):
            if new_vids[vertex_map[old]] is None:
                new_vids[vertex_map[old]] = vid
        self.vids = new_vids  # type: ignore[assignment]

        self._fold_group = None
        for e in self.edges:
            if e.fold_bend is not None:
                e.bend, e.fold_bend = e.fold_bend[1], None
            was_ascending = e.u < e.v
            e.u = survivor if e.u in dropped else e.u
            e.v = survivor if e.v in dropped else e.v
            e.collapsing = False
            if e.u != e.v and (e.u < e.v) != was_ascending:
                # Bends are measured in the frame "smaller vid -> larger vid";
                # keep the drawn shape when that frame flips.
                e.bend, e.bend_target = -e.bend, -e.bend_target
            if e.release == "glue":
                e.glow_target, e.release = 0.0, None

        self.folds = []
        self._topology_changed(appear="grow")

    # ------------------------------------------------------------------
    # Keeping the views in step with the graph
    # ------------------------------------------------------------------

    def _new_vid(self) -> int:
        self._next_vid += 1
        return self._next_vid - 1

    def _hops(self) -> np.ndarray:
        index = {vid: i for i, vid in enumerate(self.vids)}
        groups = [[index[v] for v in f.members if v in index] for f in self.folds]
        edges = [(u, v) for u, v, _ in self.graph.edges(positive_only=True)]
        shortcuts = []
        walk = self._walk
        if walk is not None and walk["left"] > 0 and walk["end"] in index:
            # Lay the open walk out as if it were already closed.
            shortcuts.append((index[walk["end"]], index[walk["start"]], walk["left"]))
        return hop_distances(self.graph.n_verts, edges, groups, shortcuts)

    def _match_vertex_count(self, n: int) -> None:
        """Recover if the graph was changed without notifying us."""
        if len(self.vids) == n:
            return
        while len(self.vids) > n:
            self.vids.pop()
        centre = self._centroid()
        while len(self.vids) < n:
            vid = self._new_vid()
            self.vids.append(vid)
            self.layout.pos[vid] = centre + 0.3 * self.L * unit(2.4 * vid)
        self._topology_changed(appear="fade")

    def _topology_changed(self, appear: str) -> list[EdgeView]:
        """Bring the views in line with the graph; return the edges created."""
        self._sync_vertices()
        created = self._sync_edges(appear)
        self.spread_labels = False   # the graph changed: labels go back to their usual place
        self._distances_dirty = True
        return created

    def _sync_vertices(self) -> None:
        present = set(self.vids)
        for vid in list(self.vertices):
            if vid not in present:
                self._dot_layer.remove(self.vertices.pop(vid).dot)
                self.layout.pos.pop(vid, None)
        for vid in self.vids:
            if vid not in self.vertices:
                dot = Dot(to3d(self.layout.pos[vid]), radius=self.vertex_radius)
                self.vertices[vid] = VertexView(dot)
                self._dot_layer.add(dot)

    def _sync_edges(self, appear: str) -> list[EdgeView]:
        """
        Make the live edges match the graph: create missing ones, fade
        out ones that vanished, and merge edges that became identical.
        """
        vids = self.vids
        wanted = {(vids[u], vids[v], label) for u, v, label in self.graph.edges(positive_only=True)}
        alive: dict[tuple, EdgeView] = {}
        for e in self.edges:
            if e.dying:
                continue
            if e.key in wanted and e.key not in alive:
                alive[e.key] = e
            elif e.key in alive:
                # Folded onto an edge that is already there: it first takes
                # that edge's shape, and fades out only once on top of it.
                e.dying, e.merge_into, e.age = True, alive[e.key], 0.0
            else:
                e.dying, e.opacity_target = True, 0.0

        created = [self._make_edge(*key, appear) for key in sorted(wanted - alive.keys(), key=str)]
        self._assign_lanes()
        for e in created:
            e.bend = e.bend_target
            if e.is_loop:
                e.loop_angle = self._free_direction(e.u, ignore=e)
        return created

    def _make_edge(self, u: int, v: int, label: str, appear: str) -> EdgeView:
        text = None
        if self.show_labels:
            text = Text(label, font_size=self.font_size)
            self._text_layer.add(text)
        curve, glow_curve, tip = VMobject(), VMobject(), VMobject()
        self._edge_layer.add(curve)
        self._glow_layer.add(glow_curve)
        self._tip_layer.add(tip)
        e = EdgeView(u, v, label, curve, glow_curve, tip, text)
        if appear == "grow":
            e.grow, e.opacity = 0.0, 1.0
        elif appear == "instant":
            e.opacity = 1.0
        self.edges.append(e)
        return e

    def _remove_edge(self, e: EdgeView) -> None:
        self._edge_layer.remove(e.curve)
        self._glow_layer.remove(e.glow_curve)
        self._tip_layer.remove(e.tip)
        if e.text is not None:
            self._text_layer.remove(e.text)
        self.edges.remove(e)

    def _live_edges(self) -> list[EdgeView]:
        return [e for e in self.edges if not e.dying]

    def _highlight(self, e: EdgeView, colour, *, instant: bool = False, release: str | None = None) -> None:
        """Colour the whole edge with ``colour``; ``release`` says when it fades back."""
        e.glow_rgb_target = rgb(colour)
        if instant or e.glow < 0.01:
            e.glow_rgb = e.glow_rgb_target.copy()
        if instant:
            e.glow = 1.0
        e.glow_target = 1.0
        e.release = release
        e.chase_start, e.front, e.thickness = None, 0.0, 1.0

    def _assign_lanes(self) -> None:
        """Spread the edges joining the same two vertices symmetrically."""
        for e, bend in self._lane_bends(self._live_edges()):
            e.bend_target = bend

    def _lane_bends(self, edges: list[EdgeView], at=lambda vid: vid) -> list[tuple[EdgeView, float]]:
        """
        The bend of each edge when its endpoints are moved by ``at`` (by
        default they stay put): edges joining the same two vertices are
        spread symmetrically, and edges that become identical share one
        lane. Bends are in the frame of the moved endpoints.
        """
        lane_of: dict[tuple, list[EdgeView]] = {}
        for e in edges:
            u, v = at(e.u), at(e.v)
            if u != v:
                lane_of.setdefault((u, v, e.label), []).append(e)
        bundles: dict[tuple[int, int], list[tuple]] = defaultdict(list)
        for key in lane_of:
            u, v, _ = key
            bundles[(min(u, v), max(u, v))].append(key)

        bends: list[tuple[EdgeView, float]] = []
        for (low, _), keys in bundles.items():
            keys.sort(key=lambda key: (self._label_rank(key[2]), key[0] != low))
            k = len(keys)
            for i, key in enumerate(keys):
                bends += [(e, (i - (k - 1) / 2) * self.lane_gap) for e in lane_of[key]]
        return bends

    def _label_rank(self, label: str) -> int:
        positive = sorted(x for x in self.graph.labels if not x.endswith("^-1"))
        return positive.index(label) if label in positive else len(positive)

    def _label_colour(self, label: str):
        if label not in self.label_colours:
            self.label_colours[label] = LABEL_COLOURS[self._label_rank(label) % len(LABEL_COLOURS)]
        return self.label_colours[label]

    # ------------------------------------------------------------------
    # Geometry queries
    # ------------------------------------------------------------------

    def _centroid(self) -> np.ndarray:
        if not self.layout.pos:
            return np.zeros(2)
        return np.mean(list(self.layout.pos.values()), axis=0)

    def _spread(self, group: list[int]) -> float:
        pts = np.array([self.layout.pos[v] for v in group])
        return float(np.max(np.linalg.norm(pts - pts.mean(axis=0), axis=1)))

    def _directions_at(
        self, vid: int, ignore: EdgeView | None = None
    ) -> list[tuple[float, EdgeView]]:
        """Directions in which the edges and loops at ``vid`` leave it, with their edges."""
        found = []
        for e in self._live_edges():
            if e is ignore or vid not in (e.u, e.v):
                continue
            if e.is_loop:
                found.append((e.loop_angle, e))
                continue
            P = self._controls(e)
            leaving = P[1] - P[0] if e.u == vid else P[2] - P[3]
            if np.linalg.norm(leaving) > 1e-9:
                found.append((angle_of(leaving), e))
        return found

    def _free_direction(self, vid: int, ignore: EdgeView | None = None) -> float:
        """The middle of the widest empty sector around ``vid``."""
        outward = self.layout.pos[vid] - self._centroid()
        default = angle_of(outward) if np.linalg.norm(outward) > 1e-6 else 0.0
        return widest_gap((a for a, _ in self._directions_at(vid, ignore)), default)

    def _free_spot(self) -> np.ndarray:
        if not self.layout.pos:
            return np.zeros(2)
        pts = np.array(list(self.layout.pos.values()))
        return np.array([pts[:, 0].max() + 2 * self.L, pts[:, 1].mean()])

    def _plan_fold(self, group: list[int], fold_edges) -> Fold:
        """
        Decide where the vertices of ``group`` meet. The fold edges share
        one endpoint, the centre; the folded vertices swing around it to
        a point one edge length away, in their average direction, or, if
        they point in opposite directions, into the widest free sector.
        """
        ends = [{self.vids[a], self.vids[b]} for a, b, _ in fold_edges]
        shared = set.intersection(*ends) if ends else set()
        if len(shared) != 1:
            return Fold(group, hold_others=True)
        centre = shared.pop()
        if centre in group:                     # everything moves onto the centre
            return Fold(group, centre, hold_others=True)

        c = self.layout.pos[centre]
        heading = np.mean([normalized(self.layout.pos[m] - c) for m in group], axis=0)
        if np.linalg.norm(heading) > 0.35:
            return Fold(group, centre, angle_of(heading), hold_others=True)

        members = set(group)
        others = [a for a, e in self._directions_at(centre) if not members & {e.u, e.v}]
        sideways = angle_of(left_normal(self.layout.pos[group[0]] - c))
        return Fold(group, centre, widest_gap(others, sideways), hold_others=True)

    def _controls(self, e: EdgeView) -> np.ndarray:
        """The four control points of edge ``e``, from the current state."""
        p, q = self.layout.pos[e.u], self.layout.pos[e.v]
        if e.is_loop:
            c1, c2 = loop_controls(p, q, e.loop_angle, self.loop_reach, self.loop_spread)
            return np.array([p, c1, c2, q])

        length = float(np.linalg.norm(q - p))
        canonical = 1.0 if e.u < e.v else -1.0
        offset = canonical * e.bend * self.L * min(1.0, length / self.L)
        c1, c2 = chord_controls(p, q, offset)
        if e.collapsing:
            # Blend from the chord into a loop as the endpoints meet.
            loopness = self._loopness(e)
            l1, l2 = loop_controls(p, q, e.loop_angle, self.loop_reach, self.loop_spread)
            c1 = (1 - loopness) * c1 + loopness * l1
            c2 = (1 - loopness) * c2 + loopness * l2
        return np.array([p, c1, c2, q])

    def _loopness(self, e: EdgeView) -> float:
        """How far an edge has turned into a loop: 0 for a normal edge, 1 for a loop."""
        if e.is_loop:
            return 1.0
        if not e.collapsing:
            return 0.0
        length = float(np.linalg.norm(self.layout.pos[e.v] - self.layout.pos[e.u]))
        return smoothstep(1.0 - length / (0.9 * self.L))

    def _label_home(self, e: EdgeView) -> np.ndarray:
        """
        Where the label of ``e`` usually sits, relative to its arrow: to the
        right of the edge (walking u -> v, at the arrow), whether the edge
        is straight or bent, so bending never moves it to the other side.
        A loop's label sits outside it, beyond its tip. For a loop that
        runs anticlockwise that is its right side anyway; for a clockwise
        one, the label crosses over in a straight line while the edge
        collapses into the loop, arriving as the loop is complete.
        """
        right = -left_normal(normalized(bezier_tangent(e.controls, 0.5)))
        outside = unit(e.loop_angle)
        loopness = self._loopness(e)
        return self.label_gap * ((1.0 - loopness) * right + loopness * outside)

    # ------------------------------------------------------------------
    # The clock
    # ------------------------------------------------------------------

    def _tick(self, dt: float) -> None:
        if len(self.vids) != self.graph.n_verts:
            self._match_vertex_count(self.graph.n_verts)
        if self._distances_dirty:
            self.layout.set_problem(self.vids, self._hops(), self.folds)
            self._distances_dirty = False

        self.layout.step(dt)
        self._animate_edges(dt)
        for e in self.edges:
            e.controls = self._controls(e)
        self._relax_loops(dt)
        self._animate_labels(dt)
        self._draw()
        if dt > 0:
            self._follow_camera(dt)
            self._time += dt
            if self.record:
                self._record_frame()

    def _animate_edges(self, dt: float) -> None:
        for view in self.vertices.values():
            view.opacity = approach(view.opacity, view.opacity_target, 6.0, dt)
        self._glow_dot_opacity = approach(self._glow_dot_opacity, self._glow_dot_target, 8.0, dt)
        if self._fold_group is not None:
            # How far the fold has come: the members' spread, shrinking
            # from where it started to zero (never going backwards).
            left = self._spread(self._fold_group) / self._fold_start_spread
            self._fold_progress = max(self._fold_progress, min(1.0, 1.0 - left))

        for e in list(self.edges):
            e.age += dt
            e.grow = min(1.0, e.grow + dt / e.grow_time)
            if e.merge_into is not None:
                self._follow_merge(e, dt)
            e.opacity = approach(e.opacity, e.opacity_target, 8.0, dt)
            if e.fold_bend is not None and self._fold_group is not None:
                start, end = e.fold_bend
                e.bend = start + (end - start) * smoothstep(self._fold_progress)
            else:
                e.bend = approach(e.bend, e.bend_target, 5.0, dt)
            if e.dying and e.opacity < 0.02:
                self._remove_edge(e)
                continue
            self._animate_highlight(e, dt)

            if e.collapsing and not e.is_loop:
                chord = self.layout.pos[e.v] - self.layout.pos[e.u]
                if np.linalg.norm(chord) > 0.2 * self.L:
                    # Loop direction: sideways, on the side the edge bulges to.
                    bulge = (1.0 if e.u < e.v else -1.0) * e.bend
                    side = math.copysign(1.0, bulge) if abs(bulge) > 1e-3 else e.collapse_side
                    e.loop_angle = angle_of(side * left_normal(chord))

    def _follow_merge(self, e: EdgeView, dt: float, rate: float = 5.0) -> None:
        """
        A duplicate edge eases into the shape of the edge it merged with
        (its bend, or its loop direction); once they coincide it fades out
        unseen behind it.
        """
        target = e.merge_into
        if target not in self.edges or target.dying:
            e.merge_into, e.opacity_target = None, 0.0
            return
        e.bend_target = target.bend
        if e.is_loop:
            e.loop_angle += wrap(target.loop_angle - e.loop_angle) * min(1.0, rate * dt)
        apart = abs(e.bend - target.bend) + (abs(wrap(e.loop_angle - target.loop_angle)) if e.is_loop else 0.0)
        if apart < 0.01 or e.age > 2.0:     # (age counts from the merge)
            e.merge_into, e.opacity_target = None, 0.0

    def _animate_highlight(self, e: EdgeView, dt: float) -> None:
        # A newly added edge stays green until it is fully drawn and has
        # (about) reached its natural length.
        if e.release == "settled" and e.grow >= 1.0:
            length = float(np.linalg.norm(self.layout.pos[e.v] - self.layout.pos[e.u]))
            if e.is_loop or abs(length / self.L - 1.0) < 0.12 or e.age > 1.5:
                e.glow_target, e.release = 0.0, None

        # Grey chasing the green along the edge, from where it was drawn;
        # the thick highlight recedes with it.
        if e.chase_start is not None and self._time >= e.chase_start:
            e.front = min(1.0, (self._time - e.chase_start) / e.chase_time)
            if e.front >= 1.0:
                e.glow = e.glow_target = e.front = 0.0
                e.chase_start, e.thickness = None, 1.0

        rising = e.glow_target > e.glow
        e.glow = approach(e.glow, e.glow_target, 6.0 if rising else 2.5, dt)
        e.glow_rgb = approach(e.glow_rgb, e.glow_rgb_target, 6.0, dt)

    def _relax_loops(self, dt: float, rate: float = 3.0, focus: float = 2.0) -> None:
        """
        Each loop is pushed away from the other directions at its vertex
        (edges and loops), more strongly by the nearer ones, so loops
        drift into the free sectors and fan out from each other.
        """
        if dt <= 0:
            return
        for e in self._live_edges():
            if not e.is_loop:
                continue
            torque = 0.0
            for phi, other in self._directions_at(e.u, ignore=e):
                x = wrap(e.loop_angle - phi)
                if abs(x) < 1e-3:
                    # Exactly on top of each other: no force would separate
                    # them, so split them in a fixed order.
                    later = self.edges.index(e) > self.edges.index(other)
                    torque += 0.5 if later else -0.5
                    continue
                torque += math.sin(x) * math.exp(focus * (math.cos(x) - 1.0))
            e.loop_angle += rate * dt * torque

    def _animate_labels(self, dt: float, rate: float = 6.0) -> None:
        for e in self.edges:
            e.label_home = self._label_home(e)

        # While spreading, every label moves towards where one step of
        # label_step wants it (repeated each frame, this relaxes like the
        # vertex layout). Otherwise a label that was spread out glides
        # back to its usual spot.
        targets = self._label_targets() if self.spread_labels and dt > 0 else {}
        speed = 0.0
        for e in self.edges:
            usual = e.label_home
            current = e.label_offset if e.label_offset is not None else usual
            target = targets.get(id(e))
            if target is not None:
                e.label_offset = approach(current, target, rate, dt)
            elif e.label_offset is not None:
                e.label_offset = approach(current, usual, rate, dt)
                if np.linalg.norm(e.label_offset - usual) < 0.01 * self.L:
                    e.label_offset = None
            if dt > 0 and e.label_offset is not None:
                speed = max(speed, float(np.linalg.norm(e.label_offset - current)) / dt)
        self._label_speed = speed

    def _draw(self) -> None:
        basepoint = self.vids[self.graph.basepoint] if self.graph.basepoint < len(self.vids) else None
        for vid, view in self.vertices.items():
            colour = YELLOW if vid == basepoint else WHITE
            view.dot.move_to(to3d(self.layout.pos[vid]))
            view.dot.set_fill(colour, opacity=view.opacity)

        grey = rgb(self.edge_colour)
        tip_length = 0.16 * min(self.L, 1.5)
        for e in self.edges:
            P = e.controls
            visible = e.opacity if e.grow > 0.01 else 0.0

            # The grey edge: the part drawn so far, from where it starts.
            a, b = sorted((e.along(0.0), e.along(e.grow)))
            e.curve.set_points(np.array([to3d(x) for x in bezier_segment(P, a, b)]))
            e.curve.set_stroke(self.edge_colour, width=self.stroke_width, opacity=visible)

            # The highlight: the drawn part not yet chased back to grey.
            glow = e.glow * visible
            glow_colour = ManimColor.from_rgb(np.clip(e.glow_rgb, 0, 1))
            ga, gb = sorted((e.along(e.front), e.along(e.grow)))
            if glow > 0.01 and e.front < e.grow:
                e.glow_curve.set_points(np.array([to3d(x) for x in bezier_segment(P, ga, gb)]))
                width = self.stroke_width * max(1.3, e.thickness)
                e.glow_curve.set_stroke(glow_colour, width=width, opacity=glow)
            else:
                e.glow_curve.set_stroke(opacity=0.0)

            # Arrow at the middle of the edge (at the drawing front while it
            # grows), larger while it sits on a thick highlight.
            t = e.along(min(0.5, e.grow))
            tip_glow = e.glow if ga - 1e-6 <= t <= gb + 1e-6 else 0.0
            size = tip_length * (1.0 + 0.4 * (e.thickness - 1.0) * tip_glow)
            mid = bezier_point(P, t)
            forward = normalized(bezier_tangent(P, t))
            side = left_normal(forward)
            back = mid - 0.5 * size * forward
            e.tip.set_points_as_corners([to3d(x) for x in (
                mid + 0.5 * size * forward,
                back + 0.38 * size * side,
                back - 0.38 * size * side,
                mid + 0.5 * size * forward,
            )])
            tip_rgb = grey + tip_glow * (np.clip(e.glow_rgb, 0, 1) - grey)
            e.tip.set_fill(ManimColor.from_rgb(tip_rgb), opacity=visible)
            e.tip.set_stroke(width=0)

            if e.text is not None:
                middle = bezier_point(P, 0.5)
                e.text.move_to(to3d(middle + self._label_offset(e)))
                e.text.set_fill(
                    self._label_colour(e.label),
                    opacity=visible * smoothstep((e.grow - 0.6) / 0.4),
                )

        # The glow dot rides the drawing front of the relator edge being
        # drawn (and waits at its end until the next edge starts).
        e = self._glow_dot_edge
        if e is not None and e in self.edges:
            self.glow_dot.move_to(to3d(bezier_point(e.controls, e.along(e.grow))))
        for disc, strength in zip(self.glow_dot, self._glow_dot_strengths):
            disc.set_fill(opacity=strength * self._glow_dot_opacity)

    def _follow_camera(self, dt: float | None, rate: float = 2.0) -> None:
        """Ease the camera towards the bounding box of the graph (snap if dt is None)."""
        frame = getattr(getattr(self.scene, "camera", None), "frame", None)
        if not self.auto_camera or frame is None or not self.vertices:
            return
        pts = np.array([self.layout.pos[v] for v in self.vertices])
        pad = self.loop_reach + 0.4 * self.L
        low, high = pts.min(axis=0) - pad, pts.max(axis=0) + pad
        aspect = frame.width / frame.height
        width = max(self.min_frame_width, high[0] - low[0], (high[1] - low[1]) * aspect)
        centre = to3d((low + high) / 2)
        if dt is None:
            frame.move_to(centre)
            frame.set(width=width)
            return
        frame.move_to(frame.get_center() + (centre - frame.get_center()) * (1 - math.exp(-rate * dt)))
        frame.set(width=approach(frame.width, width, rate, dt))

    # ------------------------------------------------------------------
    # Wedge shapes and diagnostics
    # ------------------------------------------------------------------

    def _shape_of(self, other: Graph) -> np.ndarray:
        """Relaxed layout of a graph that is about to be wedged on (cached)."""
        key = (id(other), other._version)
        if key not in self._shapes:
            edges = [(u, v) for u, v, _ in other.edges(positive_only=True)]
            self._shapes[key] = relaxed_shape(hop_distances(other.n_verts, edges), self.L)
        return self._shapes[key]

    def _record_frame(self) -> None:
        """How far vertices, edges and labels moved this frame (in edge lengths)."""
        vertex_step = max(
            (float(np.linalg.norm(self.layout.pos[v] - p)) for v, p in self._last_pos.items()
             if v in self.layout.pos),
            default=0.0,
        )
        edge_step, worst = 0.0, None
        label_step, worst_label = 0.0, None
        for e in self.edges:
            prev = self._last_controls.get(id(e))
            if prev is None or e.opacity <= 0.05:
                continue
            step = float(np.max(np.linalg.norm(e.controls - prev[:4], axis=1)))
            if step > edge_step:
                edge_step, worst = step, e.key
            if e.text is not None and len(prev) > 4:
                moved = float(np.linalg.norm(e.text.get_center()[:2] - prev[4]))
                if moved > label_step:
                    label_step, worst_label = moved, e.key
        self.frames.append({
            "t": round(self._time, 3),
            "vertex_step": vertex_step / self.L,
            "edge_step": edge_step / self.L,
            "worst_edge": worst,
            "label_step": label_step / self.L,
            "worst_label": worst_label,
        })
        self._last_pos = {v: p.copy() for v, p in self.layout.pos.items()}
        self._last_controls = {
            id(e): np.vstack([e.controls] + ([e.text.get_center()[:2]] if e.text is not None else []))
            for e in self.edges
        }
