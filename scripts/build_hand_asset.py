#!/usr/bin/env python3
"""Build CC0 rigged pianist forearms (white sleeves + cuffs) + photorealistic bare (or gloved) hands."""

import argparse
from pathlib import Path
import math
import sys
import addon_utils
import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

addon_utils.enable("bl_ext.user_default.mpfb")
from bl_ext.user_default.mpfb.services.humanservice import HumanService


def make_basis(vf: Vector, va: Vector, flip_cross: bool) -> Matrix:
    y = vf.normalized()
    n = (va.cross(y) if flip_cross else y.cross(va)).normalized()
    x = (y.cross(n) if flip_cross else n.cross(y)).normalized()
    return Matrix((x, y, n)).transposed()


def set_bone_world_rot(pbone: bpy.types.PoseBone, arm_obj: bpy.types.Object, rot_world_3x3: Matrix) -> None:
    head_world = arm_obj.matrix_world @ pbone.head
    mat_world = Matrix.Translation(head_world) @ rot_world_3x3.to_4x4()
    pbone.matrix = arm_obj.matrix_world.inverted() @ mat_world
    bpy.context.view_layer.update()


def create_bare_skin_material(name: str = "RealHumanSkin") -> bpy.types.Material:
    """Photorealistic multi-scale skin shader with AO knuckle depth, subtle SSS, pores, and natural oil sheen."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.16
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.008
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.34, 0.20)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.44

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")

    # Macro skin tone warmth variation
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 26.0
    noise_macro.inputs["Detail"].default_value = 6.0

    # Medium-fine skin pore texture tuned to survive OIDN at 6-8 Cycles samples
    noise_pore = nt.nodes.new("ShaderNodeTexNoise")
    noise_pore.inputs["Scale"].default_value = 165.0
    noise_pore.inputs["Detail"].default_value = 8.0

    # Fine horizontal knuckle crease ripples along Y
    wave_knuckle = nt.nodes.new("ShaderNodeTexWave")
    wave_knuckle.wave_type = "BANDS"
    wave_knuckle.bands_direction = "Y"
    wave_knuckle.inputs["Scale"].default_value = 95.0
    wave_knuckle.inputs["Distortion"].default_value = 3.8

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["A"].default_value = (0.39, 0.22, 0.16, 1.0)
    mix_col.inputs["B"].default_value = (0.55, 0.34, 0.25, 1.0)

    # Darken finger creases, knuckle folds, and palm crevices subtly with Ambient Occlusion
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.022

    ao_ramp = nt.nodes.new("ShaderNodeMapRange")
    ao_ramp.inputs["From Min"].default_value = 0.25
    ao_ramp.inputs["From Max"].default_value = 1.0
    ao_ramp.inputs["To Min"].default_value = 0.62
    ao_ramp.inputs["To Max"].default_value = 1.0

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.85

    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["To Min"].default_value = 0.29
    map_r.inputs["To Max"].default_value = 0.50

    mix_bump = nt.nodes.new("ShaderNodeMath")
    mix_bump.operation = "MULTIPLY_ADD"
    mix_bump.inputs[1].default_value = 0.42

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.16
    bump.inputs["Distance"].default_value = 0.0009

    nt.links.new(tex_coord.outputs["Object"], noise_macro.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Object"], noise_pore.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Object"], wave_knuckle.inputs["Vector"])
    nt.links.new(noise_macro.outputs["Fac"], mix_col.inputs["Factor"])
    nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Value"])
    nt.links.new(ao_ramp.outputs["Result"], mix_ao.inputs["B"])
    nt.links.new(mix_col.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(noise_macro.outputs["Fac"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(wave_knuckle.outputs["Fac"], mix_bump.inputs[0])
    nt.links.new(noise_pore.outputs["Fac"], mix_bump.inputs[2])
    nt.links.new(mix_bump.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_fingernail_material(name: str = "RealFingernail") -> bpy.types.Material:
    """Natural semi-glossy keratin fingernail material."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.72, 0.56, 0.49, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.19
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.55
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.55
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.18
    return mat


def _add_pbr_tex(
    nt: bpy.types.NodeTree,
    tex_path: Path,
    mapping_node: bpy.types.Node,
    colorspace: str = "Non-Color",
) -> bpy.types.Node:
    """Load and pack a tileable PBR texture image with seamless BOX projection."""
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(str(tex_path), check_existing=True)
    img.colorspace_settings.name = colorspace
    if not img.packed_file:
        img.pack()
    tex.image = img
    tex.projection = "BOX"
    tex.projection_blend = 0.25
    nt.links.new(mapping_node.outputs["Vector"], tex.inputs["Vector"])
    return tex


def create_black_glove_material(name: str = "BlackPianistGlove") -> bpy.types.Material:
    """Matte woven cashmere/suede pianist glove with Pointiness/AO knuckle crease depth and non-plastic knit grain."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    tex_dir = Path(__file__).resolve().parent.parent / "assets" / "textures"
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.11
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.14
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.0

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (18.0, 18.0, 18.0)
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    tex_alb = _add_pbr_tex(nt, tex_dir / "glove_albedo.png", mapping, "sRGB")
    tex_rgh = _add_pbr_tex(nt, tex_dir / "glove_roughness.png", mapping, "Non-Color")
    tex_bmp = _add_pbr_tex(nt, tex_dir / "glove_bump.png", mapping, "Non-Color")

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 3
    ao.inputs["Distance"].default_value = 0.018
    ao_ramp = nt.nodes.new("ShaderNodeMapRange")
    ao_ramp.inputs["From Min"].default_value = 0.20
    ao_ramp.inputs["From Max"].default_value = 1.0
    ao_ramp.inputs["To Min"].default_value = 0.25
    ao_ramp.inputs["To Max"].default_value = 0.65

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pt_ramp = nt.nodes.new("ShaderNodeMapRange")
    pt_ramp.clamp = True
    pt_ramp.inputs["From Min"].default_value = 0.44
    pt_ramp.inputs["From Max"].default_value = 0.56
    pt_ramp.inputs["To Min"].default_value = 0.55
    pt_ramp.inputs["To Max"].default_value = 1.15

    mix_crevice = nt.nodes.new("ShaderNodeMath")
    mix_crevice.operation = "MULTIPLY"

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 1.0

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.42
    bump.inputs["Distance"].default_value = 0.0010

    nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Value"])
    nt.links.new(geom.outputs["Pointiness"], pt_ramp.inputs["Value"])
    nt.links.new(ao_ramp.outputs["Result"], mix_crevice.inputs[0])
    nt.links.new(pt_ramp.outputs["Result"], mix_crevice.inputs[1])
    nt.links.new(tex_alb.outputs["Color"], mix_ao.inputs["A"])
    nt.links.new(mix_crevice.outputs["Value"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(tex_bmp.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_white_sleeve_material(name: str = "WhiteShirtSleeve") -> bpy.types.Material:
    """Textured woven cotton cuffs near the wrists, smoothly fading into dark charcoal toward the bottom edge."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    tex_dir = Path(__file__).resolve().parent.parent / "assets" / "textures"
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.24
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.06

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (14.0, 14.0, 14.0)
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    tex_alb = _add_pbr_tex(nt, tex_dir / "cotton_albedo.png", mapping, "sRGB")
    tex_rgh = _add_pbr_tex(nt, tex_dir / "cotton_roughness.png", mapping, "Non-Color")
    tex_bmp = _add_pbr_tex(nt, tex_dir / "cotton_bump.png", mapping, "Non-Color")

    # Smoothly darken lower sleeves behind the cuff so they melt cleanly into the dark concert floor
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_pos = nt.nodes.new("ShaderNodeSeparateXYZ")
    fade_map = nt.nodes.new("ShaderNodeMapRange")
    fade_map.clamp = True
    fade_map.inputs["From Min"].default_value = -0.22
    fade_map.inputs["From Max"].default_value = -0.10
    fade_map.inputs["To Min"].default_value = 0.02
    fade_map.inputs["To Max"].default_value = 0.44

    mix_dim = nt.nodes.new("ShaderNodeMix")
    mix_dim.data_type = "RGBA"
    mix_dim.blend_type = "MULTIPLY"
    mix_dim.inputs["Factor"].default_value = 1.0

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.0010

    nt.links.new(geom.outputs["Position"], sep_pos.inputs["Vector"])
    nt.links.new(sep_pos.outputs["Y"], fade_map.inputs["Value"])
    nt.links.new(tex_alb.outputs["Color"], mix_dim.inputs["A"])
    nt.links.new(fade_map.outputs["Result"], mix_dim.inputs["B"])
    nt.links.new(mix_dim.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(tex_bmp.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def assign_fingernail_faces(basemesh: bpy.types.Object, rig: bpy.types.Object, nail_mat: bpy.types.Material) -> None:
    """Assign fingernail material slot to dorsal fingertip polygons on bare human hands."""
    basemesh.data.materials.append(nail_mat)
    nail_slot = len(basemesh.data.materials) - 1
    bpy.context.view_layer.update()

    mw = basemesh.matrix_world
    rmw = rig.matrix_world
    pb = rig.pose.bones
    tip_zones = []
    for side in ("L", "R"):
        wr_pos = rmw @ pb[f"wrist.{side}"].head
        palm_center = (rmw @ pb[f"finger3-1.{side}"].head + wr_pos) * 0.5
        for fi in range(1, 6):
            b = pb[f"finger{fi}-3.{side}"]
            head = rmw @ b.head
            tail = rmw @ b.tail
            axis = (tail - head).normalized()
            # Dorsal direction points outward from the finger cylinder away from the palm/curled interior
            dorsal_guess = ((rmw @ pb[f"finger{fi}-1.{side}"].head) - palm_center + Vector((0.0, 0.0, 0.08))).normalized()
            b_z = (rmw.to_3x3() @ b.z_axis).normalized()
            b_x = (rmw.to_3x3() @ b.x_axis).normalized()
            dorsal = b_z if abs(b_z.dot(dorsal_guess)) >= abs(b_x.dot(dorsal_guess)) else b_x
            if dorsal.dot(dorsal_guess) < 0:
                dorsal = -dorsal
            tip_zones.append((head, tail, axis, dorsal, fi == 1))

    basemesh.data.polygons.foreach_set("material_index", [0] * len(basemesh.data.polygons))
    assigned = 0
    for poly in basemesh.data.polygons:
        center = mw @ poly.center
        wnorm = (mw.to_3x3() @ poly.normal).normalized()
        for head, tail, axis, dorsal, is_thumb in tip_zones:
            d_tail = (center - tail).length
            if d_tail < (0.015 if is_thumb else 0.013):
                proj = (center - head).dot(axis)
                seg_len = (tail - head).length
                if seg_len * 0.35 <= proj <= seg_len * 0.96 and wnorm.dot(dorsal) > 0.42 and wnorm.dot(axis) < 0.55:
                    poly.material_index = nail_slot
                    assigned += 1
                    break
    print(f"Assigned fingernail shader to {assigned} dorsal fingertip faces")


def build_tailored_sleeves_from_arms(basemesh: bpy.types.Object, rig: bpy.types.Object, sleeve_mat: bpy.types.Material) -> bpy.types.Object:
    """Create full-wrap white shirt sleeves + flat-cut cuffs behind the wrist."""
    bpy.context.view_layer.update()
    pb = rig.pose.bones
    wr_y = 0.5 * ((rig.matrix_world @ pb["wrist.L"].head).y + (rig.matrix_world @ pb["wrist.R"].head).y)
    cuff_end_y = wr_y - 0.032
    cuff_start_y = cuff_end_y - 0.048

    sleeve_obj = basemesh.copy()
    sleeve_obj.data = basemesh.data.copy()
    sleeve_obj.name = "WhiteSleeves"
    bpy.context.scene.collection.objects.link(sleeve_obj)
    sleeve_obj.data.materials.clear()
    sleeve_obj.data.materials.append(sleeve_mat)

    mw_sleeve = sleeve_obj.matrix_world.copy()
    mw_inv = mw_sleeve.inverted()

    bm_s = bmesh.new()
    bm_s.from_mesh(sleeve_obj.data)
    geom = bm_s.verts[:] + bm_s.edges[:] + bm_s.faces[:]
    bmesh.ops.bisect_plane(
        bm_s,
        geom=geom,
        plane_co=mw_inv @ Vector((0.0, cuff_end_y, 0.0)),
        plane_no=(mw_inv.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized(),
        clear_outer=True,
    )
    bm_s.normal_update()

    for v in bm_s.verts:
        wpos = mw_sleeve @ v.co
        wnorm = (mw_sleeve.to_3x3() @ v.normal).normalized()
        if wpos.y >= cuff_start_y:
            expand = 0.0032
        else:
            fold = 0.0012 * math.sin(wpos.y * 90.0 + v.co.x * 55.0)
            expand = 0.0062 + fold
        v.co = mw_inv @ (wpos + wnorm * expand)

    bm_s.to_mesh(sleeve_obj.data)
    bm_s.free()
    sleeve_obj.data.update()

    mw_glove = basemesh.matrix_world.copy()
    bm_g = bmesh.new()
    bm_g.from_mesh(basemesh.data)
    bm_g.verts.ensure_lookup_table()
    to_del_g = [v for v in bm_g.verts if (mw_glove @ v.co).y < (cuff_end_y - 0.030)]
    bmesh.ops.delete(bm_g, geom=to_del_g, context="VERTS")
    bm_g.to_mesh(basemesh.data)
    bm_g.free()
    basemesh.data.update()

    sol = sleeve_obj.modifiers.new("CuffThickness", "SOLIDIFY")
    sol.thickness = 0.0020
    sol.offset = 1.0
    arm_mod = sleeve_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = rig
    sub = sleeve_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    for p in sleeve_obj.data.polygons:
        p.use_smooth = True
    return sleeve_obj


def _apply_paired_world_transforms(basemesh: bpy.types.Object, rig: bpy.types.Object) -> None:
    """Apply object transforms to both rig and basemesh while keeping vertex/bone spaces aligned 1:1."""
    bpy.context.view_layer.update()
    if basemesh.data.shape_keys:
        bpy.ops.object.select_all(action="DESELECT")
        basemesh.select_set(True)
        bpy.context.view_layer.objects.active = basemesh
        bpy.ops.object.shape_key_remove(all=True, apply_mix=True)

    bm_mw = basemesh.matrix_world.copy()
    basemesh.parent = None
    basemesh.matrix_world = bm_mw

    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    bpy.ops.object.select_all(action="DESELECT")
    basemesh.select_set(True)
    bpy.context.view_layer.objects.active = basemesh
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    basemesh.parent = rig
    basemesh.matrix_parent_inverse.identity()
    bpy.context.view_layer.update()


def pose_and_isolate_hands(out_blend: Path, style: str = "bare", with_sleeves: bool = True) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)

    basemesh = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
    )
    rig = HumanService.add_builtin_rig(basemesh, "default", import_weights=True)

    # Drop Hide helpers MASK modifier cleanly (non-body helper vertices are stripped below via 'body' vgroup)
    for mod in list(basemesh.modifiers):
        if mod.type == "MASK":
            basemesh.modifiers.remove(mod)

    hand_mat = create_bare_skin_material("RealHumanSkin") if style == "bare" else create_black_glove_material("BlackPianistGlove")
    sleeve_mat = create_white_sleeve_material("WhiteShirtSleeve")
    basemesh.data.materials.clear()
    basemesh.data.materials.append(hand_mat)

    rig.rotation_euler = (0.0, 0.0, math.pi)
    _apply_paired_world_transforms(basemesh, rig)

    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    pb = rig.pose.bones

    for side, sgn in [("L", -1.0), ("R", 1.0)]:
        flip_cross = side == "R"
        bdata = rig.data.bones

        vf_src = (bdata[f"finger3-1.{side}"].head_local - bdata[f"wrist.{side}"].head_local).normalized()
        va_src = (bdata[f"finger5-1.{side}"].head_local - bdata[f"finger2-1.{side}"].head_local).normalized()
        m_src = make_basis(vf_src, va_src, flip_cross=flip_cross)

        vf_dst = Vector((0.0, 1.0, -0.02)).normalized()
        va_dst = Vector((sgn, 0.0, 0.0))
        m_dst = make_basis(vf_dst, va_dst, flip_cross=flip_cross)

        q_hand = (m_dst @ m_src.transposed()).to_quaternion()

        up1 = pb[f"upperarm01.{side}"]
        up2 = pb[f"upperarm02.{side}"]
        wr = pb[f"wrist.{side}"]

        up_rest = (bdata[f"lowerarm01.{side}"].head_local - bdata[f"upperarm01.{side}"].head_local).normalized()
        up_target = Vector((0.06 * sgn, 0.55, -0.83)).normalized()
        q_up = up_rest.rotation_difference(up_target)
        set_bone_world_rot(up1, rig, (q_up @ bdata[f"upperarm01.{side}"].matrix_local.to_3x3().to_quaternion()).to_matrix())
        set_bone_world_rot(up2, rig, (q_up @ bdata[f"upperarm02.{side}"].matrix_local.to_3x3().to_quaternion()).to_matrix())

        lo_rest = (bdata[f"wrist.{side}"].head_local - bdata[f"lowerarm01.{side}"].head_local).normalized()
        lo_target = Vector((-0.36 * sgn, 1.0, -0.05)).normalized()
        q_lo_dir = lo_rest.rotation_difference(lo_target)

        for bone_name, t_blend in [(f"lowerarm01.{side}", 0.15), (f"lowerarm02.{side}", 0.55), (f"wrist.{side}", 1.0)]:
            b_mat0 = bdata[bone_name].matrix_local.to_3x3()
            q_blend = q_lo_dir.slerp(q_hand, t_blend)
            set_bone_world_rot(pb[bone_name], rig, (q_blend @ b_mat0.to_quaternion()).to_matrix())

        wr_mat0 = bdata[f"wrist.{side}"].matrix_local.to_3x3()
        set_bone_world_rot(wr, rig, (q_hand @ wr_mat0.to_quaternion()).to_matrix())

        # Relax fingers slightly inward toward middle finger so hands never look stiffly splayed like a fan
        rest_splay_deg = {1: -8.5, 2: -7.5, 3: 0.0, 4: 7.5, 5: 13.5}
        for f_idx in range(1, 6):
            if f_idx == 1:
                curl_angles = [(1, 6), (2, 10), (3, 8)]
            elif f_idx == 5:
                curl_angles = [(1, 14), (2, 24), (3, 20)]
            else:
                curl_angles = [(1, 10), (2, 18), (3, 14)]
            for seg_idx, deg in curl_angles:
                bname = f"finger{f_idx}-{seg_idx}.{side}"
                bone = pb[bname]
                cur_rot = (rig.matrix_world @ bone.matrix).to_3x3()
                if seg_idx == 1 and rest_splay_deg[f_idx] != 0.0:
                    q_extra = Quaternion(Vector((0.0, 0.0, 1.0)), math.radians(rest_splay_deg[f_idx] * sgn)) @ Quaternion(
                        Vector((1.0, 0.0, 0.0)), math.radians(-deg)
                    )
                else:
                    q_extra = Quaternion(Vector((1.0, 0.0, 0.0)), math.radians(-deg))
                set_bone_world_rot(bone, rig, (q_extra @ cur_rot.to_quaternion()).to_matrix())

    bpy.ops.object.mode_set(mode="OBJECT")

    wr_l_world = rig.matrix_world @ pb["wrist.L"].head
    wr_r_world = rig.matrix_world @ pb["wrist.R"].head
    mid_wr = (wr_l_world + wr_r_world) * 0.5
    rig.location += Vector((-mid_wr.x, -0.068 - mid_wr.y, 0.066 - mid_wr.z))
    _apply_paired_world_transforms(basemesh, rig)

    bpy.context.view_layer.objects.active = basemesh
    if basemesh.data.shape_keys:
        bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
    for mod in list(basemesh.modifiers):
        if mod.type == "ARMATURE":
            bpy.ops.object.modifier_apply(modifier=mod.name)

    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    arm_vgroups = {
        g.index
        for g in basemesh.vertex_groups
        if any(k in g.name for k in ["lowerarm", "wrist", "metacarpal", "finger"])
    }
    body_vg = basemesh.vertex_groups.get("body")
    body_idx = body_vg.index if body_vg is not None else None
    bpy.context.view_layer.objects.active = basemesh
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    for v in basemesh.data.vertices:
        in_body = body_idx is None or any(vg.group == body_idx and vg.weight > 0.5 for vg in v.groups)
        keep = in_body and any(vg.group in arm_vgroups and vg.weight > 0.25 for vg in v.groups)
        v.select = not keep
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.delete(type="VERT")
    bpy.ops.object.mode_set(mode="OBJECT")

    if style == "bare":
        assign_fingernail_faces(basemesh, rig, create_fingernail_material("RealFingernail"))
    else:
        disp = basemesh.modifiers.new(name="GloveThickness", type="DISPLACE")
        disp.strength = 0.00045
        bpy.context.view_layer.objects.active = basemesh
        bpy.ops.object.modifier_apply(modifier=disp.name)

    if with_sleeves:
        build_tailored_sleeves_from_arms(basemesh, rig, sleeve_mat)

    arm_mod = basemesh.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = rig
    arm_mod.use_deform_preserve_volume = True
    sub = basemesh.modifiers.new(name="Subsurf", type="SUBSURF")
    sub.levels = 1
    sub.render_levels = 1

    for p in basemesh.data.polygons:
        p.use_smooth = True

    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"Saved {style} pianist hand asset (sleeves={with_sleeves}) -> {out_blend}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--style", default="gloved", choices=["bare", "gloved"])
    parser.add_argument("--no-sleeves", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    root = Path(__file__).resolve().parent.parent
    out_path = Path(args.out) if args.out else (root / "assets" / "piano_hands.blend")
    pose_and_isolate_hands(out_path, style=args.style, with_sleeves=not args.no_sleeves)
