"""
Animations of Cayley graph constructions (stallings_amalgams/manim_relax.py).

From Python, render any presentation:

    from render_demo import render_presentation
    render_presentation(["a", "b"], [["a", "a"], ["b", "b", "b"]], name="Z2_Z3")

Or render one of the scenes below with the manim command line:

    manim -pql render_demo.py CayleyTraced1

-p opens the video when done; -ql is low quality (fast), -qm / -qh are
higher quality. Running this file (python render_demo.py) renders the
videos in docs/.
"""

import shutil
from pathlib import Path

from manim import MovingCameraScene, tempconfig

from stallings_amalgams.graph import Graph
from stallings_amalgams.groups import get_Cayley_traced
from stallings_amalgams.manim_relax import RelaxedGraphEngine
from stallings_amalgams.presentation import Presentation

HERE = Path(__file__).resolve().parent


def relaxed_cayley(scene: MovingCameraScene, generators, relators, builder=get_Cayley_traced,
                   timeout=300.0, **engine_options):
    """
    Animate a Cayley graph construction with RelaxedGraphEngine in ``scene``
    and let the result settle. ``timeout`` is in seconds of animation (not of
    rendering), so where an infinite group's construction stops does not
    depend on how fast the frames are rendered.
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


def render_presentation(
    presentation: Presentation | list[str],
    relators: list[list[str]] | None = None,
    *,
    name: str = "Cayley",
    output: str | Path | None = None,
    quality: str = "medium_quality",
    timeout: float = 60.0,
    preview: bool = False,
    **engine_options,
) -> Path:
    """
    Render a video of the Cayley graph of a presentation being built with
    ``get_Cayley_traced``, and return the path of the video.

    Parameters
    ----------
    presentation : Presentation or list[str]
        A ``Presentation``, or just its generators (then pass ``relators``).
    relators : list[list[str]], optional
        The relators, when ``presentation`` is a list of generators.
    name : str
        Name of the video file (without extension).
    output : str or Path, optional
        Where to copy the finished video (e.g. ``"docs/Z6.mp4"``). Without
        it, the video stays in ``media/`` next to this file.
    quality : str
        Manim quality: "low_quality", "medium_quality", "high_quality", ...
    timeout : float
        Seconds of animation after which the construction stops; this is
        what ends the video for an infinite group.
    preview : bool
        Open the video when it is done.
    **engine_options
        Passed to ``RelaxedGraphEngine`` (e.g. ``edge_length``, ``fold_stillness``).

    Examples
    --------
    >>> render_presentation(["a", "b"], [["a", "a"], ["b", "b", "b"], ["a", "b", "a", "b^-1"]],
    ...                     name="Z6", output="docs/Z6.mp4")
    """
    if isinstance(presentation, Presentation):
        generators, relators = presentation.generators, presentation.relators
    else:
        generators, relators = presentation, relators or []

    class CayleyScene(MovingCameraScene):
        def construct(self):
            relaxed_cayley(self, generators, relators, timeout=timeout, **engine_options)

    settings = {"quality": quality, "media_dir": str(HERE / "media"),
                "output_file": name, "preview": preview}
    with tempconfig(settings):
        scene = CayleyScene()
        scene.render()
        video = Path(scene.renderer.file_writer.movie_file_path)

    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(video, output)
        return output
    return video


# ---------------------------------------------------------------------------
# Scenes for the manim command line
# ---------------------------------------------------------------------------

Z6 = (["a", "b"], [["a", "a"], ["b", "b", "b"], ["a", "b", "a", "b^-1"]])
FREE = (["a", "b"], [])


class CayleyTraced1(MovingCameraScene):
    """Cayley graph of Z/6 = <a, b | a^2, b^3, abab^-1>, tracing each relator as a walk."""

    def construct(self):
        relaxed_cayley(self, *Z6)


class CayleyTracedfree(MovingCameraScene):
    """The free group on a and b: its (infinite) Cayley graph, grown for 15 s."""

    def construct(self):
        relaxed_cayley(self, *FREE, timeout=15.0)


if __name__ == "__main__":
    render_presentation(*Z6, name="CayleyTraced1", output=HERE / "docs" / "CayleyTraced1.mp4")
    render_presentation(*FREE, name="CayleyTracedfree", timeout=15.0,
                        output=HERE / "docs" / "CayleyTracedfree.mp4")
