"""
Render with:

    manim -pql render_demo.py GrowDemo
    manim -pql render_demo.py FoldDemo

-p opens the video when done. -q l is low quality (fast).
Use -qm or -qh for higher quality once the animation looks right.
"""

from stallings_amalgams.manim_live import LiveScene


class GrowDemo(LiveScene):
    """Grow the Cayley graph of Z/2 * Z/3 step by step."""

    initial_labels = ["a", "b"]
    label_policy = "none"
    edge_length = 1.5

    def steps(self, engine):
        # Each yield is one animation step.

        # Add an a-edge from the basepoint.
        yield lambda e: e.add_edge(0, -1, "a")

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