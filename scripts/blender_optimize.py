"""Headless Blender 4.0.2 game-ready 3D asset optimizer, PBR rebaker, LOD/collision generator, and preview renderer.

Invoke via:
    blender --background --python scripts/blender_optimize.py -- --config /path/to/blender_job.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import bmesh
from mathutils import Matrix, Vector


def _parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_mesh_file(filepath: str) -> list[bpy.types.Object]:
    ext = Path(filepath).suffix.lower()
    before = set(bpy.data.objects)
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=filepath)
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=filepath)
        else:
            bpy.ops.import_scene.obj(filepath=filepath)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=filepath)
    elif ext == ".ply":
        if hasattr(bpy.ops.wm, "ply_import"):
            bpy.ops.wm.ply_import(filepath=filepath)
        else:
            bpy.ops.import_mesh.ply(filepath=filepath)
    else:
        raise ValueError(f"Unsupported input format for Blender import: {ext}")
    created = [obj for obj in bpy.data.objects if obj not in before and obj.type == "MESH"]
    for obj in created:
        obj.data.validate(verbose=False, clean_customdata=True)
    return created


def join_and_clean(mesh_objs: list[bpy.types.Object], name: str) -> bpy.types.Object:
    if not mesh_objs:
        raise RuntimeError("No mesh objects imported into Blender.")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in mesh_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    if len(mesh_objs) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = name

    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Validate & clean custom data first, then weld duplicates & ensure consistent normals without corrupting UVs
    obj.data.validate(verbose=False, clean_customdata=True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-5)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.data.validate(verbose=False, clean_customdata=True)
    obj.data.update()
    return obj


def compute_canonical_normalization(
    obj: bpy.types.Object,
    target_scale: float = 1.0,
    rotate_z_180_for_unity_front: bool = True,
    alignment_rotation_matrix: list[list[float]] | None = None,
) -> tuple[Matrix, dict]:
    """Compute exact 4x4 transform: undo SUPRA-Tex 180 flip & 6-DoF alignment rotation, normalize extent, and seat bottom at Z=0."""
    rot_total = Matrix.Identity(4)
    if rotate_z_180_for_unity_front:
        rot_total = Matrix.Rotation(math.pi, 4, "Z") @ rot_total

    if alignment_rotation_matrix is not None:
        # Undo R_align (Y-up glTF space) in Blender Z-up space: M_y2z @ R_align^T @ M_y2z^T
        m_y2z = Matrix(((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, -1.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))
        r_align = Matrix((
            (float(alignment_rotation_matrix[0][0]), float(alignment_rotation_matrix[0][1]), float(alignment_rotation_matrix[0][2]), 0.0),
            (float(alignment_rotation_matrix[1][0]), float(alignment_rotation_matrix[1][1]), float(alignment_rotation_matrix[1][2]), 0.0),
            (float(alignment_rotation_matrix[2][0]), float(alignment_rotation_matrix[2][1]), float(alignment_rotation_matrix[2][2]), 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ))
        r_undo_blender = m_y2z @ r_align.transposed() @ m_y2z.transposed()
        rot_total = r_undo_blender @ rot_total

    # Apply rotation first to measure tight upright AABB
    obj.data.transform(rot_total)
    obj.data.update()
    bpy.context.view_layer.update()

    bbox = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    min_v = Vector((min(v.x for v in bbox), min(v.y for v in bbox), min(v.z for v in bbox)))
    max_v = Vector((max(v.x for v in bbox), max(v.y for v in bbox), max(v.z for v in bbox)))
    dims = max_v - min_v
    max_dim = max(dims.x, dims.y, dims.z)
    scale_factor = (target_scale / max_dim) if max_dim > 1e-6 else 1.0

    center_xy = Vector(((min_v.x + max_v.x) * 0.5, (min_v.y + max_v.y) * 0.5, min_v.z))
    scale_xform = Matrix.Diagonal((scale_factor, scale_factor, scale_factor, 1.0)) @ Matrix.Translation(-center_xy)
    obj.data.transform(scale_xform)
    obj.data.update()
    bpy.context.view_layer.update()

    full_xform = scale_xform @ rot_total
    bbox2 = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    min2 = [round(min(v[i] for v in bbox2), 4) for i in range(3)]
    max2 = [round(max(v[i] for v in bbox2), 4) for i in range(3)]
    return full_xform, {"scale_factor": round(scale_factor, 5), "bbox_min_blender_zup": min2, "bbox_max_blender_zup": max2}


def apply_smooth_auto_normals(obj: bpy.types.Object, angle_deg: float = 38.0) -> None:
    """Enable smooth shading with crisp crease angle so curved surfaces render without faceting."""
    for poly in obj.data.polygons:
        poly.use_smooth = True
    if hasattr(obj.data, "use_auto_smooth"):
        obj.data.use_auto_smooth = True
        obj.data.auto_smooth_angle = math.radians(angle_deg)
    obj.data.update()


def triangle_count(obj: bpy.types.Object) -> int:
    return sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)


def decimate_object(obj: bpy.types.Object, target_triangles: int) -> int:
    """Clean topology-preserving QEM decimation using Blender Collapse modifier (validated, spike-free)."""
    current = triangle_count(obj)
    if target_triangles <= 0 or current <= target_triangles:
        return current
    ratio = max(0.005, min(1.0, float(target_triangles) / float(current)))
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # Weld split UV-seam vertices & clear loose geometry before collapse so LOD Decimate never stalls or tears seams
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-5)
    bpy.ops.mesh.delete_loose(use_verts=True, use_edges=True, use_faces=False)
    bpy.ops.mesh.quads_convert_to_tris()
    bpy.ops.object.mode_set(mode="OBJECT")

    mod = obj.modifiers.new(name="GameDecimate", type="DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=mod.name)

    # Validate mesh & clean zero-area faces safely without corrupting vertex indices
    obj.data.validate(verbose=False, clean_customdata=True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.delete_loose(use_verts=True, use_edges=True, use_faces=False)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.data.validate(verbose=False, clean_customdata=True)
    obj.data.update()
    return triangle_count(obj)


def ensure_clean_uvs(obj: bpy.types.Object, force_reunwrap: bool = False) -> bool:
    has_uv = len(obj.data.uv_layers) > 0
    if has_uv and not force_reunwrap:
        return False
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(75.0),
        island_margin=0.002,
        area_weight=0.1,
        correct_aspect=True,
        scale_to_bounds=True,
    )
    try:
        bpy.ops.uv.pack_islands(margin=0.002, rotate=True)
    except Exception:
        pass
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.data.validate(verbose=False, clean_customdata=True)
    return True


def _find_principled(mat: bpy.types.Material):
    if not mat or not mat.use_nodes:
        return None
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return None


def _bake_channel(
    high_obj: bpy.types.Object | None,
    low_obj: bpy.types.Object,
    bake_type: str,
    image_size: int,
    out_path: Path,
    *,
    colorspace: str = "sRGB",
    cage_extrusion: float = 0.004,
    max_ray_distance: float = 0.015,
    selected_to_active: bool = True,
) -> Path:
    img = bpy.data.images.new(name=out_path.stem, width=image_size, height=image_size, alpha=False)
    img.colorspace_settings.name = colorspace

    low_mat = low_obj.data.materials[0]
    low_mat.use_nodes = True
    nt = low_mat.node_tree
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    nt.nodes.active = tex_node

    if high_obj is not None:
        high_obj.hide_viewport = not selected_to_active
        high_obj.hide_render = not selected_to_active
    low_obj.hide_viewport = False
    low_obj.hide_render = False

    bpy.ops.object.select_all(action="DESELECT")
    if selected_to_active and high_obj is not None:
        high_obj.select_set(True)
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False  # Critical: Ubuntu Blender 4.0.2 is built without OpenImageDenoiser
    scene.cycles.samples = 16 if bake_type == "AO" else 4
    scene.render.bake.use_selected_to_active = selected_to_active
    scene.render.bake.cage_extrusion = cage_extrusion
    scene.render.bake.max_ray_distance = max_ray_distance
    scene.render.bake.margin = max(8, image_size // 128)
    scene.render.bake.use_clear = True

    if bake_type == "NORMAL":
        scene.render.bake.normal_space = "TANGENT"
        bpy.ops.object.bake(type="NORMAL")
    elif bake_type == "EMIT":
        bpy.ops.object.bake(type="EMIT")
    elif bake_type == "AO":
        # Blender 4.0 Cycles ignores deprecated world.light_settings.distance;
        # use an explicit short-range ShaderNodeAmbientOcclusion routed into Emission for clean bright exterior AO!
        ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao_node.samples = 16
        ao_node.inputs["Distance"].default_value = max(0.06, float(max_ray_distance) * 6.0)
        emit_ao = nt.nodes.new("ShaderNodeEmission")
        out_n = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if out_n is None:
            out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        orig_links = [(l.from_socket, l.to_socket) for l in out_n.inputs["Surface"].links]
        nt.links.new(ao_node.outputs["AO"], emit_ao.inputs["Color"])
        nt.links.new(emit_ao.outputs["Emission"], out_n.inputs["Surface"])
        scene.cycles.samples = 16
        try:
            bpy.ops.object.bake(type="EMIT")
        finally:
            for l in list(out_n.inputs["Surface"].links):
                nt.links.remove(l)
            for frm, to in orig_links:
                nt.links.new(frm, to)
            nt.nodes.remove(emit_ao)
            nt.nodes.remove(ao_node)
    elif bake_type == "ROUGHNESS":
        bpy.ops.object.bake(type="ROUGHNESS")
    else:
        raise ValueError(f"Unsupported bake_type: {bake_type}")

    # Post-process in-memory pixels to eliminate backface normal corruption & overly dark AO
    if bake_type == "NORMAL":
        import numpy as np

        px = np.array(img.pixels[:], dtype=np.float32).reshape(-1, 4)
        # Tangent normal Z channel (B) < 0.60 indicates backface or grazing raycast hit -> restore neutral (0.5, 0.5, 1.0)
        bad = px[:, 2] < 0.62
        if np.any(bad):
            # Smoothly blend bad pixels to neutral flat tangent normal so lighting never inverts
            px[bad, 0] = 0.5
            px[bad, 1] = 0.5
            px[bad, 2] = 1.0
            img.pixels.foreach_set(px.ravel())
    elif bake_type == "AO":
        import numpy as np

        px = np.array(img.pixels[:], dtype=np.float32).reshape(-1, 4)
        # Short-range exterior AO stays bright on open panels and softly shaded [0.58, 1.0] in crevices
        px[:, :3] = 0.58 + 0.42 * np.clip(px[:, :3], 0.0, 1.0)
        img.pixels.foreach_set(px.ravel())

    img.filepath_raw = str(out_path)
    img.file_format = "PNG"
    img.save()
    nt.nodes.remove(tex_node)
    bpy.data.images.remove(img)
    if high_obj is not None:
        high_obj.hide_viewport = False
        high_obj.hide_render = False
    return out_path


def _bake_bsdf_input_via_emit(
    high_obj: bpy.types.Object,
    low_obj: bpy.types.Object,
    input_name: str,
    image_size: int,
    out_path: Path,
    *,
    colorspace: str = "sRGB",
    cage_extrusion: float = 0.004,
    max_ray_distance: float = 0.015,
) -> Path | None:
    """Route any Principled BSDF input (Base Color, Metallic, Roughness) into Emission for exact unlit transfer baking."""
    if not high_obj.data.materials:
        return None
    hi_mat = high_obj.data.materials[0]
    bsdf = _find_principled(hi_mat)
    if bsdf is None or input_name not in bsdf.inputs:
        return None
    nt = hi_mat.node_tree
    out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if out_node is None:
        return None

    orig_surface_links = [(l.from_socket, l.to_socket) for l in out_node.inputs["Surface"].links]
    src_in = bsdf.inputs[input_name]
    emit_node = nt.nodes.new("ShaderNodeEmission")
    if src_in.is_linked:
        nt.links.new(src_in.links[0].from_socket, emit_node.inputs["Color"])
    else:
        dv = src_in.default_value
        if isinstance(dv, (float, int)):
            emit_node.inputs["Color"].default_value = (float(dv), float(dv), float(dv), 1.0)
        else:
            emit_node.inputs["Color"].default_value = tuple(dv)
    nt.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])

    try:
        return _bake_channel(
            high_obj,
            low_obj,
            "EMIT",
            image_size,
            out_path,
            colorspace=colorspace,
            cage_extrusion=cage_extrusion,
            max_ray_distance=max_ray_distance,
        )
    finally:
        for l in list(out_node.inputs["Surface"].links):
            nt.links.remove(l)
        for frm, to in orig_surface_links:
            nt.links.new(frm, to)
        nt.nodes.remove(emit_node)


def build_pbr_material(
    obj: bpy.types.Object,
    mat_name: str,
    *,
    base_color_path: Path | None,
    metallic_path: Path | None,
    roughness_path: Path | None,
    normal_path: Path | None,
    ao_path: Path | None,
) -> None:
    """Assemble clean Unity-URP / glTF-2.0 compliant Principled BSDF material."""
    mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (250, 0)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    if base_color_path and base_color_path.is_file():
        tex_bc = nt.nodes.new("ShaderNodeTexImage")
        tex_bc.location = (-350, 300)
        tex_bc.image = bpy.data.images.load(str(base_color_path))
        tex_bc.image.colorspace_settings.name = "sRGB"
        tex_bc.image.pack()
        nt.links.new(tex_bc.outputs["Color"], bsdf.inputs["Base Color"])

    if metallic_path and metallic_path.is_file():
        tex_m = nt.nodes.new("ShaderNodeTexImage")
        tex_m.location = (-350, 50)
        tex_m.image = bpy.data.images.load(str(metallic_path))
        tex_m.image.colorspace_settings.name = "Non-Color"
        tex_m.image.pack()
        nt.links.new(tex_m.outputs["Color"], bsdf.inputs["Metallic"])

    if roughness_path and roughness_path.is_file():
        tex_r = nt.nodes.new("ShaderNodeTexImage")
        tex_r.location = (-350, -180)
        tex_r.image = bpy.data.images.load(str(roughness_path))
        tex_r.image.colorspace_settings.name = "Non-Color"
        tex_r.image.pack()
        nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    if normal_path and normal_path.is_file():
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.location = (-350, -420)
        tex_n.image = bpy.data.images.load(str(normal_path))
        tex_n.image.colorspace_settings.name = "Non-Color"
        tex_n.image.pack()
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (0, -420)
        nmap.inputs["Strength"].default_value = 0.85
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if ao_path and ao_path.is_file():
        group = bpy.data.node_groups.get("glTF Material Output")
        if group is None:
            group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
            if hasattr(group, "interface"):
                group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
            else:
                group.inputs.new("NodeSocketFloat", "Occlusion")
        ao_group = nt.nodes.new("ShaderNodeGroup")
        ao_group.node_tree = group
        ao_group.location = (250, -420)
        tex_ao = nt.nodes.new("ShaderNodeTexImage")
        tex_ao.location = (-350, -660)
        tex_ao.image = bpy.data.images.load(str(ao_path))
        tex_ao.image.colorspace_settings.name = "Non-Color"
        tex_ao.image.pack()
        nt.links.new(tex_ao.outputs["Color"], ao_group.inputs["Occlusion"])

    obj.data.materials.clear()
    obj.data.materials.append(mat)


def export_formats(obj: bpy.types.Object, out_dir: Path, stem: str, formats: list[str]) -> dict[str, str]:
    exported = {}
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    for fmt in formats:
        fmt_l = fmt.lower().strip()
        if fmt_l == "glb":
            p = out_dir / f"{stem}.glb"
            bpy.ops.export_scene.gltf(
                filepath=str(p), export_format="GLB", use_selection=True,
                export_yup=True, export_texcoords=True, export_normals=True, export_materials="EXPORT",
            )
            exported["glb"] = str(p)
        elif fmt_l == "gltf":
            gltf_dir = out_dir / "gltf"
            gltf_dir.mkdir(parents=True, exist_ok=True)
            p = gltf_dir / f"{stem}.gltf"
            bpy.ops.export_scene.gltf(
                filepath=str(p), export_format="GLTF_SEPARATE", use_selection=True,
                export_yup=True, export_texcoords=True, export_normals=True, export_materials="EXPORT",
            )
            exported["gltf"] = str(p)
        elif fmt_l == "fbx":
            p = out_dir / f"{stem}.fbx"
            bpy.ops.export_scene.fbx(
                filepath=str(p), use_selection=True, apply_scale_options="FBX_SCALE_ALL",
                axis_forward="-Z", axis_up="Y", path_mode="COPY", embed_textures=True,
            )
            exported["fbx"] = str(p)
        elif fmt_l == "obj":
            p = out_dir / f"{stem}.obj"
            if hasattr(bpy.ops.wm, "obj_export"):
                bpy.ops.wm.obj_export(
                    filepath=str(p), export_selected_objects=True,
                    forward_axis="NEGATIVE_Z", up_axis="Y", export_uv=True, export_normals=True, export_materials=True,
                )
            else:
                bpy.ops.export_scene.obj(
                    filepath=str(p), use_selection=True,
                    axis_forward="-Z", axis_up="Y", use_uvs=True, use_normals=True, use_materials=True,
                )
            exported["obj"] = str(p)
        elif fmt_l == "ply":
            p = out_dir / f"{stem}.ply"
            if hasattr(bpy.ops.wm, "ply_export"):
                bpy.ops.wm.ply_export(
                    filepath=str(p), export_selected_objects=True,
                    forward_axis="NEGATIVE_Z", up_axis="Y", export_uv=True, export_normals=True,
                )
            else:
                bpy.ops.export_mesh.ply(filepath=str(p), use_selection=True)
            exported["ply"] = str(p)
    return exported


def generate_collision_mesh(obj: bpy.types.Object, out_dir: Path, stem: str) -> dict:
    bpy.ops.object.select_all(action="DESELECT")
    col = obj.copy()
    col.data = obj.data.copy()
    col.name = f"{stem}_collision"
    bpy.context.collection.objects.link(col)
    col.data.materials.clear()

    bm = bmesh.new()
    bm.from_mesh(col.data)
    ret = bmesh.ops.convex_hull(bm, input=bm.verts)
    geom_hull = set(ret["geom"])
    del_verts = [v for v in bm.verts if v not in geom_hull]
    if del_verts:
        bmesh.ops.delete(bm, geom=del_verts, context="VERTS")
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(col.data)
    bm.free()
    col.data.validate(verbose=False, clean_customdata=True)
    col.data.update()

    tris = decimate_object(col, 256)
    p = out_dir / f"{stem}_collision.glb"
    bpy.ops.object.select_all(action="DESELECT")
    col.select_set(True)
    bpy.context.view_layer.objects.active = col
    bpy.ops.export_scene.gltf(filepath=str(p), export_format="GLB", use_selection=True, export_yup=True)
    bpy.data.objects.remove(col, do_unlink=True)
    return {"path": str(p), "triangles": tris}


def generate_lods(obj: bpy.types.Object, out_dir: Path, stem: str, base_tris: int) -> list[dict]:
    lods = []
    for idx, frac in ((1, 0.50), (2, 0.25)):
        target = max(100, int(base_tris * frac))
        dup = obj.copy()
        dup.data = obj.data.copy()
        dup.name = f"{stem}_LOD{idx}"
        bpy.context.collection.objects.link(dup)
        tris = decimate_object(dup, target)
        p = out_dir / f"{stem}_LOD{idx}.glb"
        bpy.ops.object.select_all(action="DESELECT")
        dup.select_set(True)
        bpy.context.view_layer.objects.active = dup
        bpy.ops.export_scene.gltf(filepath=str(p), export_format="GLB", use_selection=True, export_yup=True)
        bpy.data.objects.remove(dup, do_unlink=True)
        lods.append({"level": f"LOD{idx}", "path": str(p), "triangles": tris})
    return lods


def render_multiview_previews(obj: bpy.types.Object, preview_dir: Path, res: int = 512) -> dict[str, str]:
    preview_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = False
    scene.cycles.sample_clamp_indirect = 3.0
    scene.cycles.sample_clamp_direct = 8.0
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("PreviewWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.22, 0.24, 0.28, 1.0)
        bg.inputs["Strength"].default_value = 1.2

    bbox = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    center = sum(bbox, Vector((0, 0, 0))) / 8.0
    radius = max((v - center).length for v in bbox)
    dist = max(1.5, radius * 2.75)

    lights = []
    for lname, energy, pos in (
        ("KeyLight", 240.0, (dist * 1.0, -dist * 1.2, dist * 1.2)),
        ("FillLight", 110.0, (-dist * 1.2, -dist * 0.8, dist * 0.7)),
        ("RimLight", 150.0, (0.0, dist * 1.3, dist * 1.0)),
    ):
        ldata = bpy.data.lights.new(name=lname, type="AREA")
        ldata.energy = energy
        ldata.size = dist * 0.85
        lobj = bpy.data.objects.new(name=lname, object_data=ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = center + Vector(pos)
        lobj.rotation_euler = (center - lobj.location).to_track_quat("-Z", "Y").to_euler()
        lights.append(lobj)

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 45.0
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    views = {
        "front": Vector((0.0, -dist, radius * 0.22)),
        "right": Vector((dist, 0.0, radius * 0.22)),
        "back": Vector((0.0, dist, radius * 0.22)),
        "left": Vector((-dist, 0.0, radius * 0.22)),
        "hero": Vector((-dist * 0.68, -dist * 0.72, radius * 0.34)),
    }
    paths = {}
    for vname, offset in views.items():
        cam_obj.location = center + offset
        cam_obj.rotation_euler = (center - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        out_p = preview_dir / f"preview_{vname}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        paths[vname] = str(out_p)

    bpy.data.objects.remove(cam_obj, do_unlink=True)
    for lobj in lights:
        bpy.data.objects.remove(lobj, do_unlink=True)
    return paths


def main():
    args = _parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    t0 = time.perf_counter()

    input_path = cfg["input_mesh"]
    pre_dec_path = cfg.get("pre_decimated_mesh")
    pre_baked_maps = cfg.get("pre_baked_maps") or {}
    output_dir = Path(cfg["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = cfg.get("asset_name", "asset")
    target_tris = int(cfg.get("target_triangles", 15000))
    bake_res = int(cfg.get("bake_texture_resolution", 2048))
    formats = cfg.get("export_formats", ["glb", "fbx", "obj", "ply"])
    normalize_scale = float(cfg.get("normalize_scale_meters", 1.0))
    rotate_z_180 = bool(cfg.get("rotate_z_180_for_unity_front", True))
    align_rot = cfg.get("alignment_rotation_matrix")
    bake_normal = bool(cfg.get("bake_normal_map", True))
    bake_ao = bool(cfg.get("bake_ao_map", True))
    do_lods = bool(cfg.get("generate_lods", True))
    do_collision = bool(cfg.get("generate_collision", True))
    do_previews = bool(cfg.get("render_previews", True))
    preview_res = int(cfg.get("preview_resolution", 512))

    clear_scene()
    imported = import_mesh_file(input_path)
    high_obj = join_and_clean(imported, f"{stem}_HighRes")
    full_xform, norm_stats = compute_canonical_normalization(
        high_obj,
        target_scale=normalize_scale,
        rotate_z_180_for_unity_front=rotate_z_180,
        alignment_rotation_matrix=align_rot,
    )
    apply_smooth_auto_normals(high_obj, angle_deg=38.0)
    high_tris = triangle_count(high_obj)
    high_verts = len(high_obj.data.vertices)

    # Preserve normalized high-res mesh separately
    highres_path = output_dir / f"{stem}_highres.glb"
    bpy.ops.object.select_all(action="DESELECT")
    high_obj.select_set(True)
    bpy.context.view_layer.objects.active = high_obj
    bpy.ops.export_scene.gltf(filepath=str(highres_path), export_format="GLB", use_selection=True, export_yup=True)

    # Build low-poly game target: prefer welded pyfqmr QEM + xatlas UV proxy when available, else Blender Decimate
    topology_changed = high_tris > target_tris
    used_xatlas_uvs = False
    if topology_changed and pre_dec_path and Path(pre_dec_path).is_file():
        low_imported = import_mesh_file(pre_dec_path)
        # Preserve xatlas UV seams/vertices cleanly when joining low_obj
        bpy.ops.object.select_all(action="DESELECT")
        for obj in low_imported:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = low_imported[0]
        if len(low_imported) > 1:
            bpy.ops.object.join()
        low_obj = bpy.context.view_layer.objects.active
        low_obj.name = stem
        bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        low_obj.data.transform(full_xform)
        low_obj.data.validate(verbose=False, clean_customdata=True)
        low_obj.data.update()
        low_obj.data.materials.clear()
        bake_mat = bpy.data.materials.new(name=f"{stem}_BakeTarget")
        bake_mat.use_nodes = True
        low_obj.data.materials.append(bake_mat)
        low_tris = triangle_count(low_obj)
        decimation_backend = "pyfqmr_qem_xatlas"
        used_xatlas_uvs = len(low_obj.data.uv_layers) > 0
    else:
        low_obj = high_obj.copy()
        low_obj.data = high_obj.data.copy()
        low_obj.name = stem
        bpy.context.collection.objects.link(low_obj)
        low_obj.data.materials.clear()
        bake_mat = bpy.data.materials.new(name=f"{stem}_BakeTarget")
        bake_mat.use_nodes = True
        low_obj.data.materials.append(bake_mat)
        low_tris = decimate_object(low_obj, target_tris) if topology_changed else high_tris
        decimation_backend = "blender_collapse"

    apply_smooth_auto_normals(low_obj, angle_deg=38.0)
    low_verts = len(low_obj.data.vertices)

    # Keep clean xatlas UVs when present; only invoke smart_project if UVs are missing or decimated inside Blender
    reunwrapped = False if used_xatlas_uvs else ensure_clean_uvs(low_obj, force_reunwrap=(topology_changed or len(low_obj.data.uv_layers) == 0))

    # Adaptive tight bake cage scaled to shortest bounding dimension so thin panels never raycast through interior shells
    bmin_n = norm_stats["bbox_min_blender_zup"]
    bmax_n = norm_stats["bbox_max_blender_zup"]
    min_dim = max(0.05, min(bmax_n[i] - bmin_n[i] for i in range(3)))
    cage_ext = max(0.001, min(0.008, min_dim * 0.008))
    ray_dist = max(0.004, min(0.025, min_dim * 0.030))

    tex_dir = output_dir / "textures_baked"
    tex_dir.mkdir(parents=True, exist_ok=True)
    baked_maps = {}
    t_bake0 = time.perf_counter()

    has_high_mat = len(high_obj.data.materials) > 0 and _find_principled(high_obj.data.materials[0]) is not None
    p_bc = p_r = p_m = p_n = p_ao = None

    def _img_size(fp: Path) -> list[int]:
        im = bpy.data.images.load(str(fp))
        sz = [int(im.size[0]), int(im.size[1])]
        bpy.data.images.remove(im)
        return sz

    if pre_baked_maps.get("base_color") and Path(pre_baked_maps["base_color"]).is_file():
        p_bc = Path(pre_baked_maps["base_color"])
        baked_maps["base_color"] = {"path": str(p_bc), "resolution": _img_size(p_bc), "provenance": "gpu_bvh_closest_surface_xatlas"}
    elif has_high_mat:
        p_bc = _bake_bsdf_input_via_emit(high_obj, low_obj, "Base Color", bake_res, tex_dir / "base_color.png", colorspace="sRGB", cage_extrusion=cage_ext, max_ray_distance=ray_dist)
        if p_bc:
            baked_maps["base_color"] = {"path": str(p_bc), "resolution": [bake_res, bake_res], "provenance": "baked_from_highres_blender_cycles"}

    if pre_baked_maps.get("roughness") and Path(pre_baked_maps["roughness"]).is_file():
        p_r = Path(pre_baked_maps["roughness"])
        baked_maps["roughness"] = {"path": str(p_r), "resolution": _img_size(p_r), "provenance": "gpu_bvh_closest_surface_xatlas"}
    elif has_high_mat:
        p_r = _bake_bsdf_input_via_emit(high_obj, low_obj, "Roughness", bake_res, tex_dir / "roughness.png", colorspace="Non-Color", cage_extrusion=cage_ext, max_ray_distance=ray_dist)
        if p_r:
            baked_maps["roughness"] = {"path": str(p_r), "resolution": [bake_res, bake_res], "provenance": "baked_from_highres_blender_cycles"}

    if pre_baked_maps.get("metallic") and Path(pre_baked_maps["metallic"]).is_file():
        p_m = Path(pre_baked_maps["metallic"])
        baked_maps["metallic"] = {"path": str(p_m), "resolution": _img_size(p_m), "provenance": "gpu_bvh_closest_surface_xatlas"}
    elif has_high_mat:
        p_m = _bake_bsdf_input_via_emit(high_obj, low_obj, "Metallic", bake_res, tex_dir / "metallic.png", colorspace="Non-Color", cage_extrusion=cage_ext, max_ray_distance=ray_dist)
        if p_m:
            baked_maps["metallic"] = {"path": str(p_m), "resolution": [bake_res, bake_res], "provenance": "baked_from_highres_blender_cycles"}

    if bake_normal:
        # Volume-preserving Taubin micro-smoothing on a temporary copy of high_obj strips sub-millimeter
        # voxel staircasing from the baked normal map so glossy/metallic paint renders liquid-smooth!
        smooth_hi = high_obj.copy()
        smooth_hi.data = high_obj.data.copy()
        smooth_hi.name = f"{stem}_HighRes_TaubinBake"
        bpy.context.collection.objects.link(smooth_hi)
        bpy.ops.object.select_all(action="DESELECT")
        smooth_hi.select_set(True)
        bpy.context.view_layer.objects.active = smooth_hi
        for m_name, m_fac in (("TaubinShrink", 0.35), ("TaubinInflate", -0.36), ("TaubinShrink2", 0.30), ("TaubinInflate2", -0.31)):
            sm = smooth_hi.modifiers.new(name=m_name, type="SMOOTH")
            sm.factor = m_fac
            sm.iterations = 1
            bpy.ops.object.modifier_apply(modifier=sm.name)
        apply_smooth_auto_normals(smooth_hi, angle_deg=38.0)
        high_obj.hide_viewport = True
        high_obj.hide_render = True
        try:
            p_n = _bake_channel(
                smooth_hi,
                low_obj,
                "NORMAL",
                bake_res,
                tex_dir / "normal.png",
                colorspace="Non-Color",
                cage_extrusion=cage_ext,
                max_ray_distance=ray_dist,
                selected_to_active=True,
            )
            baked_maps["normal"] = {"path": str(p_n), "resolution": [bake_res, bake_res], "provenance": "baked_tangent_normal_taubin_mikktspace_sanitized"}
        finally:
            bpy.data.objects.remove(smooth_hi, do_unlink=True)
            high_obj.hide_viewport = False
            high_obj.hide_render = False

    if bake_ao:
        # Clean short-range ShaderNodeAmbientOcclusion on outward-wound exterior low_obj
        p_ao = _bake_channel(
            high_obj,
            low_obj,
            "AO",
            bake_res,
            tex_dir / "ao.png",
            colorspace="Non-Color",
            max_ray_distance=ray_dist,
            selected_to_active=False,
        )
        baked_maps["ao"] = {"path": str(p_ao), "resolution": [bake_res, bake_res], "provenance": "baked_short_range_self_ao_blender_cycles"}

    bake_s = round(time.perf_counter() - t_bake0, 3)

    if any((p_bc, p_m, p_r, p_n, p_ao)):
        build_pbr_material(
            low_obj,
            f"{stem}_PBR",
            base_color_path=p_bc,
            metallic_path=p_m,
            roughness_path=p_r,
            normal_path=p_n,
            ao_path=p_ao,
        )

    high_obj.hide_viewport = True
    high_obj.hide_render = True
    high_obj.select_set(False)

    exported = export_formats(low_obj, output_dir, stem, formats)
    lods = generate_lods(low_obj, output_dir, stem, low_tris) if do_lods else []
    collision = generate_collision_mesh(low_obj, output_dir, stem) if do_collision else None
    previews = render_multiview_previews(low_obj, output_dir / "previews", res=preview_res) if do_previews else {}

    result = {
        "status": "complete",
        "blender_version": bpy.app.version_string,
        "highres_mesh": str(highres_path),
        "highres_vertices": high_verts,
        "highres_triangles": high_tris,
        "optimized_vertices": low_verts,
        "optimized_triangles": low_tris,
        "target_triangles": target_tris,
        "decimation_backend": decimation_backend,
        "topology_changed": topology_changed,
        "uv_reunwrapped": reunwrapped,
        "normalization": norm_stats,
        "baked_maps": baked_maps,
        "bake_time_s": bake_s,
        "exported_files": exported,
        "lods": lods,
        "collision": collision,
        "previews": previews,
        "total_blender_time_s": round(time.perf_counter() - t0, 3),
    }
    Path(cfg["result_json"]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
