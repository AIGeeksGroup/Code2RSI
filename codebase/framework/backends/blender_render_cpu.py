import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_render as shared
import bpy


def setup_cpu(args):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.frame_start = args.start_frame
    scene.frame_end = args.end_frame
    scene.render.fps = args.fps
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    shared._add_minimal_flat_light()


if __name__ == '__main__':
    shared._setup_common_render = setup_cpu
    shared.main()
