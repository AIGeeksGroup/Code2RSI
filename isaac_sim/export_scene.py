"""Export any Blender scene to animated USD; run in standalone Blender Python."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_blend(blend: Path, output: Path, *, name: str | None = None,
                 source_model: str | None = None) -> Path:
    """Write scene.usdc and manifest.json without saving the source .blend."""
    blend, output = Path(blend).resolve(), Path(output).resolve()
    if not blend.is_file():
        raise FileNotFoundError(blend)
    if blend.suffix.lower() != ".blend":
        raise ValueError(f"Expected a .blend scene, got {blend}")
    if any((output / filename).exists() for filename in ("scene.usdc", "manifest.json")):
        raise FileExistsError(f"Use a new export directory: {output}")
    import bpy

    before = sha256(blend)
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    scene = bpy.context.scene
    transmission_materials = []
    for material in bpy.data.materials:
        if not material.use_nodes:
            continue
        for node in material.node_tree.nodes:
            if node.type != "BSDF_PRINCIPLED":
                continue
            transmission = node.inputs.get("Transmission Weight")
            if transmission is None or transmission.default_value <= 0:
                continue
            transmission_materials.append({
                "name": material.name, "transmission": transmission.default_value,
                "ior": node.inputs["IOR"].default_value,
                "roughness": node.inputs["Roughness"].default_value,
                "color": list(node.inputs["Base Color"].default_value[:3]),
            })
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "case": name or blend.stem, "scene": "scene.usdc", "source_model": source_model,
        "source_blend": str(blend), "source_sha256": before,
        "mode": "original_baked_animation_import", "new_physx_simulation": False,
        "blender_version": bpy.app.version_string,
        "frame_start": scene.frame_start, "frame_end": scene.frame_end,
        "fps": scene.render.fps / scene.render.fps_base,
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "camera": scene.camera.name if scene.camera else None,
        "transmission_materials": transmission_materials,
        "objects": [{"name": obj.name, "type": obj.type} for obj in scene.objects],
        "material_limitations": "USD Preview Surface converts supported shader nodes; procedural shaders may differ from Cycles.",
    }
    result = bpy.ops.wm.usd_export(
        filepath=str(output / "scene.usdc"), check_existing=False,
        selected_objects_only=False, export_animation=True, export_shapekeys=False,
        export_materials=True, generate_preview_surface=True,
        export_lights=True, export_cameras=True, convert_world_material=False,
        export_textures_mode="NEW", relative_paths=True, root_prim_path="/World",
        author_blender_name=True, evaluation_mode="RENDER",
    )
    if "FINISHED" not in result:
        raise RuntimeError(f"USD export failed: {result}")
    if sha256(blend) != before:
        raise RuntimeError("Source Blender file changed during export")
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"EXPORTED {manifest['case']}: {scene.frame_start}..{scene.frame_end}", flush=True)
    return manifest_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blend", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory for scene.usdc and manifest.json")
    parser.add_argument("--name", help="Task/scene label; defaults to the Blender file stem")
    parser.add_argument("--source-model", help="Optional provenance label")
    args = parser.parse_args(argv)
    export_blend(args.blend, args.output, name=args.name, source_model=args.source_model)
    return 0


if __name__ == "__main__":
    # Blender forwards its own arguments to Python; script flags follow --.
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None
    raise SystemExit(main(argv))
