"""
Render with:

    manim -pql render_demo.py GrowDemo
    manim -pql render_demo.py FoldDemo

-p opens the video when done. -q l is low quality (fast).
Use -qm or -qh for higher quality once the animation looks right.
"""

from manim import MovingCameraScene

from stallings_amalgams.manim_live import LiveGraphEngine, LiveScene
from stallings_amalgams.groups import get_Cayley
from stallings_amalgams.graph import Graph
class GrowDemo(LiveScene):
    """Grow the Cayley graph of Z/2 * Z/3 step by step."""

    initial_labels = ["a", "b"]
    label_policy = "none"
    edge_length = 1.5

    def steps(self, engine):
        # Each yield is one animation step.

        # Add an a-edge from the basepoint.
        yield lambda e: e.add_edge(0, -1, "a")
        yield lambda e: e.add_edge(1, 0, "a")

        # Add a b-edge from the basepoint.
        yield lambda e: e.add_edge(0, -1, "b")

        # Close the a-cycle: from vertex 1 back to vertex 0.
        yield lambda e: e.add_edge(1, 0, "a")

        # Close the b-cycle: three b-edges, forming a triangle.
        yield lambda e: e.add_edge(2, -1, "b")
        yield lambda e: e.add_edge(3, 0, "b")

        # Fold any remaining parallel edges.
        yield lambda e: e.fold()


class FoldDemo(LiveScene):
    """Build a small graph, then animate the folding."""

    initial_labels = ["a", "b"]
    label_policy = "none"
    edge_length = 1.5

    def steps(self, engine):
        # Build a small graph with structure to fold.
        yield lambda e: e.add_edge(0, -1, "a")
        yield lambda e: e.add_edge(0, -1, "a")   # parallel a-edge, will fold
        yield lambda e: e.add_edge(0, -1, "b")
        yield lambda e: e.add_edge(1, 2, "b")
        yield lambda e: e.fold()

class CayleyDemo1(MovingCameraScene):

    def construct(self):

        def install_observer(G: Graph) -> None:
            engine = LiveGraphEngine(
                self,
                G,
                edge_length=1.5,
                label_policy="none",
                run_time=0.5,

            )

            engine.install()

        G, complete = get_Cayley(
            ["a", "b"],
            [
                ["a", "a"],
                ["b", "b", "b"],
                ["a", "b", "a", "b^-1"],
            ],
            observer_factory=install_observer,
            timeout=30.0,
        )

        self.wait(1)
        print(complete)

class CayleyDemo2(MovingCameraScene):

    def construct(self):

        def install_observer(G: Graph) -> None:
            engine = LiveGraphEngine(
                self,
                G,
                edge_length=1.5,
                label_policy="none",
                run_time=0.5,

            )

            engine.install()

        G, complete = get_Cayley(
            ["a", "b"],
            [
                
            ],
            observer_factory=install_observer,
            timeout=30.0,
        )

        self.wait(1)
        print(complete)

# ---------------------------------------------------------------------------
# Scenes using the relaxing-layout engine (stallings_amalgams/manim_relax.py)
# ---------------------------------------------------------------------------

from stallings_amalgams.manim_relax import RelaxedGraphEngine
from stallings_amalgams.groups import get_Cayley_traced


def relaxed_cayley(scene: MovingCameraScene, generators, relators, builder=get_Cayley, timeout=300.0, **engine_options):
    """
    Animate a Cayley graph construction with RelaxedGraphEngine and let the
    result settle. ``timeout`` is in seconds of animation (not of rendering),
    so where an infinite group's construction stops does not depend on how
    fast the frames are rendered.
    """
    engines = []

    def install_observer(G: Graph) -> None:
        engine = RelaxedGraphEngine(scene, G, **engine_options)
        engine.install()
        engines.append(engine)

    def animation_time() -> float:
        return engines[0].time if engines else 0.0

    G, complete = builder(generators, relators, observer_factory=install_observer,
                          timeout=timeout, clock=animation_time)
    if not complete:
        print(f"relaxed_cayley: stopped after {timeout} s of animation; the graph is not complete")
    engines[0].settle()
    scene.wait(2)
    return G, complete, engines[0]


class CayleyRelax1(MovingCameraScene):
    """Cayley graph of <a, b | a^2, b^3, abab^-1> (Z/6)."""

    def construct(self):
        relaxed_cayley(self, ["a", "b"], [["a", "a"], ["b", "b", "b"], ["a", "b", "a", "b^-1"]])


class CayleyRelaxS3(MovingCameraScene):
    """Cayley graph of S3 = <a, b | a^2, b^3, abab>."""

    def construct(self):
        relaxed_cayley(self, ["a", "b"], [["a", "a"], ["b", "b", "b"], ["a", "b", "a", "b"]])


class CayleyTraced1(MovingCameraScene):
    """Z/6 again, tracing each relator as a walk instead of wedging."""

    def construct(self):
        relaxed_cayley(self, ["a", "b"], [["a", "a"], ["b", "b", "b"], ["a", "b", "a", "b^-1"]],
                       builder=get_Cayley_traced)


class CayleyTracedS3(MovingCameraScene):
    """S3, tracing each relator as a walk instead of wedging."""

    def construct(self):
        relaxed_cayley(self, ["a", "b"], [["a", "a"], ["b", "b", "b"], ["a", "b", "a", "b"]],
                       builder=get_Cayley_traced)


class CayleyTracedfree(MovingCameraScene):
    """S3, tracing each relator as a walk instead of wedging."""

    def construct(self):
        relaxed_cayley(self, ["a", "b"], [],
                       builder=get_Cayley_traced, timeout=15.0)


class FoldRelax(MovingCameraScene):
    """Folding that turns edges between the folded vertices into loops."""

    def construct(self):
        G = Graph(["a", "b"])
        engine = RelaxedGraphEngine(self, G)
        engine.install()
        G.add_edge(0, -1, "a")      # 0 -a-> 1
        G.add_edge(1, 0, "a")       # 1 -a-> 0   (lens with the first)
        G.add_edge(0, -1, "b")      # 0 -b-> 2
        G.add_edge(0, 2, "a")       # 0 -a-> 2   (fold: 1 and 2 merge)
        G.add_edge(2, 1, "b")       # 2 -b-> 1
        G.fold()
        engine.settle()
        self.wait(1)
