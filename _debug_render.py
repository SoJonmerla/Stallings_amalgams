import traceback
from manim import config
import render_demo

config.quality = "low_quality"
config.media_dir = "media"
config.output_file = "FoldDemo_debug"

scene = render_demo.FoldDemo()
try:
    scene.render()
    print("render ok")
except Exception:
    traceback.print_exc()
    raise
