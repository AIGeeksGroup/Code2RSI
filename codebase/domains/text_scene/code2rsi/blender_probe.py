import argparse
import json
import math
import sys
from pathlib import Path
import bpy
import mathutils

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'framework/backends'))
from blender_render import _clear_scene, _load_scene_code


def main():
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--scene-code')
    source.add_argument('--blend-file')
    p.add_argument('--output', required=True)
    args = p.parse_args(sys.argv[sys.argv.index('--') + 1:])
    if args.scene_code:
        _clear_scene()
        namespace = {'bpy': bpy, 'math': math, 'mathutils': mathutils,
                     '__file__': str(Path(args.scene_code).resolve()), '__name__': 'generated_scene'}
        path = Path(args.scene_code)
        exec(compile(_load_scene_code(path), str(path), 'exec'), namespace)
        namespace['create_scene']()
        bpy.ops.wm.save_as_mainfile(filepath=args.output)
        return
    bpy.ops.wm.open_mainfile(filepath=args.blend_file, use_scripts=False)
    checks = [{'name': 'create_scene_execution', 'ok': True, 'detail': 'create_scene returned normally'}]
    for frame in (1, 61, 121):
        bpy.context.scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        objects = [o for o in bpy.context.scene.objects if o.type == 'MESH' and not o.hide_render]
        verts, faces, area, finite = 0, 0, 0.0, True
        for obj in objects:
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            try:
                verts += len(mesh.vertices)
                faces += len(mesh.polygons)
                finite &= all(math.isfinite(v) for row in evaluated.matrix_world for v in row)
                finite &= all(math.isfinite(v) for point in mesh.vertices for v in point.co)
                area += sum(poly.area for poly in mesh.polygons)
            finally:
                evaluated.to_mesh_clear()
        checks.extend([
            {'name': f'mesh_geometry_frame_{frame}', 'ok': verts > 0 and faces > 0,
             'detail': f'{len(objects)} render-enabled meshes, {verts} vertices, {faces} faces'},
            {'name': f'finite_geometry_frame_{frame}', 'ok': bool(objects) and bool(finite) and math.isfinite(area),
             'detail': 'All sampled vertex coordinates and transforms must be finite'},
            {'name': f'nonzero_surface_frame_{frame}', 'ok': math.isfinite(area) and area > 1e-10,
             'detail': f'Total local-space surface area: {area}'},
        ])
    result = {'metric': 'blender_execution_contract', 'score': 100 * sum(x['ok'] for x in checks) / len(checks),
              'execution_ok': True, 'checks': checks, 'all_checks_pass': all(x['ok'] for x in checks),
              'physical_correctness': None, 'task_completed': None}
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
