#!/usr/bin/env python3
"""Build a CC0 rigged pianist forearms (white sleeves + cuffs) + black-gloved hands Blender asset."""

from pathlib import Path
import math
import time
import addon_utils
import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

addon_utils.enable("bl_ext.user_default.mpfb")
from bl_ext.user_default.mpfb.services.humanservice import HumanService


def make_basis(vf: Vector, va: Vector, flip_cross: bool) -> Matrix:
    """Build orthonormal 3x3 basis from forward (wrist->knuckle) and across (index->pinky)."""
    y = vf.normalized()
    n = (va.cross(y) if flip_cross else y.cross(va)).normalized()
    x = (y.cross(n) if flip_cross else n.cross(y)).normalized()
    return Matrix((x, y, n)).transposed()


def set_bone_world_rot(pbone: bpy.types.PoseBone, arm_obj: bpy.types.Object, rot_world_3x3: Matrix) -> None:
    head_world = arm_obj.matrix_world @ pbone.head
    mat_world = Matrix.Translation(head_world) @ rot_world_3x3.to_4x4()
    pbone.matrix = arm_obj.matrix_world.inverted() @ mat_world
    bpy.context.view_layer.update()


def create_black_glove_material(name: str = "BlackPianistGlove") -> bpy.types.Material:
    """Real textured dark lambskin/suede pianist glove with fine leather grain & crease roughness."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.34
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.18

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")

    # Fine leather pebble grain (Voronoi) + macro skin/leather variation (Noise)
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 520.0
    vor.feature = "F1"

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 45.0
    noise.inputs["Detail"].default_value = 6.0

    # Mix Base Color subtly between deep charcoal leather and warm dark crease
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["A"].default_value = (0.011, 0.010, 0.011, 1.0)
    mix_col.inputs["B"].default_value = (0.026, 0.024, 0.025, 1.0)

    # Roughness variation (0.38..0.64) so knuckles catch soft warm leather sheen
    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["From Min"].default_value = 0.25
    map_r.inputs["From Max"].default_value = 0.75
    map_r.inputs["To Min"].default_value = 0.38
    map_r.inputs["To Max"].default_value = 0.64

    # Combine Voronoi pebble + Noise into bump
    mix_bump = nt.nodes.new("ShaderNodeMath")
    mix_bump.operation = "MULTIPLY_ADD"
    mix_bump.inputs[1].default_value = 0.65

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.16
    bump.inputs["Distance"].default_value = 0.0008

    nt.links.new(tex_coord.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], mix_col.inputs["Factor"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(vor.outputs["Distance"], mix_bump.inputs[0])
    nt.links.new(noise.outputs["Fac"], mix_bump.inputs[2])
    nt.links.new(mix_bump.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_white_sleeve_material(name: str = "WhiteShirtSleeve") -> bpy.types.Material:
    """Real textured woven cotton-twill dress shirt sleeve (realistic dim-room albedo, zero neon glow)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.25
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.10

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")

    # Cross-woven warp + weft cotton twill pattern
    wave_u = nt.nodes.new("ShaderNodeTexWave")
    wave_u.wave_type = "BANDS"
    wave_u.bands_direction = "X"
    wave_u.inputs["Scale"].default_value = 340.0
    wave_u.inputs["Distortion"].default_value = 0.6

    wave_v = nt.nodes.new("ShaderNodeTexWave")
    wave_v.wave_type = "BANDS"
    wave_v.bands_direction = "Y"
    wave_v.inputs["Scale"].default_value = 340.0
    wave_v.inputs["Distortion"].default_value = 0.6

    weave_add = nt.nodes.new("ShaderNodeMath")
    weave_add.operation = "ADD"

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 28.0
    noise.inputs["Detail"].default_value = 5.0

    # Natural off-white cotton albedo (0.48..0.56) so warm spotlight renders crisp folds without blowing out
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["A"].default_value = (0.48, 0.47, 0.45, 1.0)
    mix_col.inputs["B"].default_value = (0.58, 0.57, 0.55, 1.0)

    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["To Min"].default_value = 0.72
    map_r.inputs["To Max"].default_value = 0.88

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.09
    bump.inputs["Distance"].default_value = 0.0008

    nt.links.new(tex_coord.outputs["Object"], wave_u.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Object"], wave_v.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(wave_u.outputs["Fac"], weave_add.inputs[0])
    nt.links.new(wave_v.outputs["Fac"], weave_add.inputs[1])
    nt.links.new(noise.outputs["Fac"], mix_col.inputs["Factor"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(weave_add.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_tailored_sleeves_from_arms(basemesh: bpy.types.Object, rig: bpy.types.Object, sleeve_mat: bpy.types.Material) -> bpy.types.Object:
    """Create full-wrap white shirt sleeves + cuffs behind the wrist in exact world coordinates."""
    bpy.context.view_layer.update()
    pb = rig.pose.bones
    wr_y = 0.5 * ((rig.matrix_world @ pb["wrist.L"].head).y + (rig.matrix_world @ pb["wrist.R"].head).y)
    cuff_end_y = wr_y - 0.028
    cuff_start_y = cuff_end_y - 0.048

    # Duplicate basemesh (which already has forearms+hands) in world space
    sleeve_obj = basemesh.copy()
    sleeve_obj.data = basemesh.data.copy()
    sleeve_obj.name = "WhiteSleeves"
    bpy.context.scene.collection.objects.link(sleeve_obj)
    sleeve_obj.data.materials.clear()
    sleeve_obj.data.materials.append(sleeve_mat)

    mw_sleeve = sleeve_obj.matrix_world.copy()
    mw_inv = mw_sleeve.inverted()

    # Keep ONLY forearm vertices behind cuff_end_y using an exact flat bisect plane for a crisp cuff edge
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

    # Expand sleeve outward along vertex normals in world space (+4.5mm cuff, +8mm sleeve with gentle folds)
    for v in bm_s.verts:
        wpos = mw_sleeve @ v.co
        wnorm = (mw_sleeve.to_3x3() @ v.normal).normalized()
        if wpos.y >= cuff_start_y:
            expand = 0.0032
        else:
            fold = 0.0012 * math.sin(wpos.y * 90.0 + wpos.x * 55.0)
            expand = 0.0060 + fold
        v.co = mw_inv @ (wpos + wnorm * expand)

    bm_s.to_mesh(sleeve_obj.data)
    bm_s.free()
    sleeve_obj.data.update()

    # Trim covered forearm vertices on the black-glove mesh well inside the cuff (world Y < cuff_end_y - 0.030)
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


def pose_and_isolate_hands(out_blend: Path, preview_png: Path | None = None) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Create human in meters (MakeHuman base unit = 10cm, so scale=0.1 -> ~1.7m tall)
    basemesh = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
    )
    rig = HumanService.add_builtin_rig(basemesh, "default", import_weights=True)

    glove_mat = create_black_glove_material("BlackPianistGlove")
    sleeve_mat = create_white_sleeve_material("WhiteShirtSleeve")
    basemesh.data.materials.clear()
    basemesh.data.materials.append(glove_mat)

    # Rotate character 180 deg around Z so pianist faces +Y (Left hand = -X bass, Right hand = +X treble)
    rig.rotation_euler = (0.0, 0.0, math.pi)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bpy.context.view_layer.update()

    bpy.ops.object.mode_set(mode="POSE")
    pb = rig.pose.bones

    for side, sgn in [("L", -1.0), ("R", 1.0)]:
        flip_cross = side == "R"
        bdata = rig.data.bones

        vf_src = (bdata[f"finger3-1.{side}"].head_local - bdata[f"wrist.{side}"].head_local).normalized()
        va_src = (bdata[f"finger5-1.{side}"].head_local - bdata[f"finger2-1.{side}"].head_local).normalized()
        m_src = make_basis(vf_src, va_src, flip_cross=flip_cross)

        # Target pianist hand frame: palm flat down, gentle forward downward tilt
        vf_dst = Vector((0.0, 1.0, -0.08)).normalized()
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
        lo_target = Vector((-0.02 * sgn, 1.0, -0.05)).normalized()
        q_lo_dir = lo_rest.rotation_difference(lo_target)

        for bone_name, t_blend in [(f"lowerarm01.{side}", 0.45), (f"lowerarm02.{side}", 0.78), (f"wrist.{side}", 1.0)]:
            b_mat0 = bdata[bone_name].matrix_local.to_3x3()
            q_blend = q_lo_dir.slerp(q_hand, t_blend)
            set_bone_world_rot(pb[bone_name], rig, (q_blend @ b_mat0.to_quaternion()).to_matrix())

        wr_mat0 = bdata[f"wrist.{side}"].matrix_local.to_3x3()
        set_bone_world_rot(wr, rig, (q_hand @ wr_mat0.to_quaternion()).to_matrix())

        # Deeper natural arched pianist finger posture so wrist sits near front edge of keys (Y ~ -0.035)
        for f_idx in range(1, 6):
            curl_angles = [(1, 24), (2, 42), (3, 34)] if f_idx > 1 else [(1, 14), (2, 18), (3, 14)]
            for seg_idx, deg in curl_angles:
                bname = f"finger{f_idx}-{seg_idx}.{side}"
                bone = pb[bname]
                cur_rot = (rig.matrix_world @ bone.matrix).to_3x3()
                if f_idx == 1 and seg_idx == 1:
                    q_extra = Quaternion(Vector((0.0, 0.0, 1.0)), math.radians(10 * sgn)) @ Quaternion(
                        Vector((1.0, 0.0, 0.0)), math.radians(-deg)
                    )
                else:
                    q_extra = Quaternion(Vector((1.0, 0.0, 0.0)), math.radians(-deg))
                set_bone_world_rot(bone, rig, (q_extra @ cur_rot.to_quaternion()).to_matrix())

    bpy.ops.object.mode_set(mode="OBJECT")

    # Translate rig so average wrist sits right at the front lip of the keyboard (Y=-0.035, Z=0.078)
    wr_l_world = rig.matrix_world @ pb["wrist.L"].head
    wr_r_world = rig.matrix_world @ pb["wrist.R"].head
    mid_wr = (wr_l_world + wr_r_world) * 0.5
    rig.location += Vector((-mid_wr.x, -0.035 - mid_wr.y, 0.078 - mid_wr.z))
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

    # Bake posed mesh & apply pose as new rest pose
    bpy.context.view_layer.objects.active = basemesh
    if basemesh.data.shape_keys:
        basemesh.shape_key_clear()
    for mod in list(basemesh.modifiers):
        if mod.type == "ARMATURE":
            bpy.ops.object.modifier_apply(modifier=mod.name)

    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Keep only forearms + hands
    arm_vgroups = {
        g.index
        for g in basemesh.vertex_groups
        if any(k in g.name for k in ["lowerarm", "wrist", "metacarpal", "finger"])
    }
    bpy.context.view_layer.objects.active = basemesh
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    for v in basemesh.data.vertices:
        keep = any(vg.group in arm_vgroups and vg.weight > 0.25 for vg in v.groups)
        v.select = not keep
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.delete(type="VERT")
    bpy.ops.object.mode_set(mode="OBJECT")

    # Build fitted white dress-shirt sleeves + folded cuffs directly from arm mesh
    build_tailored_sleeves_from_arms(basemesh, rig, sleeve_mat)

    disp = basemesh.modifiers.new(name="GloveThickness", type="DISPLACE")
    disp.strength = 0.0008
    arm_mod = basemesh.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = rig
    sub = basemesh.modifiers.new(name="Subsurf", type="SUBSURF")
    sub.levels = 1
    sub.render_levels = 1

    for p in basemesh.data.polygons:
        p.use_smooth = True

    for side in ["L", "R"]:
        wr_pos = pb[f"wrist.{side}"].head
        tips = [pb[f"finger{i}-3.{side}"].tail for i in range(1, 6)]
        dx_tips = [round(t.x - wr_pos.x, 4) for t in tips]
        dy_tips = [round(t.y - wr_pos.y, 4) for t in tips]
        dz_tips = [round(t.z - wr_pos.z, 4) for t in tips]
        print(f"Side {side}: wrist={tuple(round(v, 4) for v in wr_pos)} dx={dx_tips} dy={dy_tips} dz={dz_tips}")

    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"Saved gloved hands + white sleeves asset -> {out_blend}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    pose_and_isolate_hands(root / "assets" / "piano_hands.blend")
