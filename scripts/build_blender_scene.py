#!/usr/bin/env python3
"""Build realistic tapered 88-key grand piano + black-gloved IK hands + clean studio lighting."""

import argparse
import json
import math
from pathlib import Path
import sys
import bmesh
import bpy
from mathutils import Euler, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from midi_fingering import (
    BLACK_KEY_HEIGHT_M,
    BLACK_KEY_LEN_M,
    BLACK_KEY_WIDTH_M,
    BLACK_OFFSET_RATIO,
    BLACK_PC,
    MIDI_MAX,
    MIDI_MIN,
    WHITE_KEY_LEN_M,
    WHITE_KEY_PITCH_M,
    WHITE_KEY_WIDTH_M,
)


TEXTURE_DIR = Path(__file__).resolve().parent.parent / "assets" / "textures"


def _add_pbr_tex(
    nt: bpy.types.NodeTree,
    tex_path: Path,
    mapping_node: bpy.types.Node,
    colorspace: str = "Non-Color",
) -> bpy.types.Node:
    """Load seamless PBR map with BOX projection."""
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(str(tex_path), check_existing=True)
    img.colorspace_settings.name = colorspace
    tex.image = img
    tex.projection = "BOX"
    tex.projection_blend = 0.25
    nt.links.new(mapping_node.outputs["Vector"], tex.inputs["Vector"])
    return tex


IMPACT_PALETTES = {
    "violet": (0.58, 0.28, 1.00),
    "gold": (1.00, 0.72, 0.24),
    "cyan": (0.24, 0.80, 1.00),
    "crimson": (1.00, 0.24, 0.38),
    "off": (0.00, 0.00, 0.00),
}


def make_key_material(name: str, is_black: bool, impact_rgb: tuple[float, float, float] = (0.58, 0.28, 1.00), pitch: int = 60) -> bpy.types.Material:
    """Photoreal mineral-ivory or carved obsidian-ebony key shader with deep gap AO and shoulder edge speculars."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")

    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (6.0, 2.2, 6.0)
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    prefix = "ebony" if is_black else "ivory"
    tex_alb = _add_pbr_tex(nt, TEXTURE_DIR / f"{prefix}_albedo.png", mapping, "sRGB")
    tex_rgh = _add_pbr_tex(nt, TEXTURE_DIR / f"{prefix}_roughness.png", mapping, "Non-Color")
    tex_bmp = _add_pbr_tex(nt, TEXTURE_DIR / f"{prefix}_bump.png", mapping, "Non-Color")

    # Subtle per-key tonal jitter + AO gap shadow between adjacent keys
    key_var = 0.96 + 0.06 * (((pitch * 37) % 13) / 12.0)
    mix_tint = nt.nodes.new("ShaderNodeMix")
    mix_tint.data_type = "RGBA"
    mix_tint.blend_type = "MULTIPLY"
    mix_tint.inputs["Factor"].default_value = 1.0
    if is_black:
        mix_tint.inputs["B"].default_value = (0.020 * key_var, 0.020 * key_var, 0.022 * key_var, 1.0)
    else:
        mix_tint.inputs["B"].default_value = (0.86 * key_var, 0.83 * key_var, 0.78 * key_var, 1.0)

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.015
    ao_ramp = nt.nodes.new("ShaderNodeMapRange")
    ao_ramp.inputs["From Min"].default_value = 0.14
    ao_ramp.inputs["From Max"].default_value = 1.0
    ao_ramp.inputs["To Min"].default_value = 0.24 if not is_black else 0.26
    ao_ramp.inputs["To Max"].default_value = 1.0

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.94

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.0004

    if is_black:
        bump.inputs["Strength"].default_value = 0.08
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.28
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.14
            bsdf.inputs["Coat Roughness"].default_value = 0.10
    else:
        bump.inputs["Strength"].default_value = 0.04
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.48
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.46
            bsdf.inputs["Coat Roughness"].default_value = 0.05

    bsdf.inputs["Emission Color"].default_value = (*impact_rgb, 1.0)

    # Localized strike glow strictly at the back 18% of the key under the falling bar
    sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    map_range = nt.nodes.new("ShaderNodeMapRange")
    map_range.clamp = True
    map_range.inputs["From Min"].default_value = 0.80
    map_range.inputs["From Max"].default_value = 0.99
    map_range.inputs["To Min"].default_value = 0.0
    map_range.inputs["To Max"].default_value = 1.0

    val_node = nt.nodes.new("ShaderNodeValue")
    val_node.name = "KeyGlowAmount"
    val_node.outputs[0].default_value = 0.0

    mult = nt.nodes.new("ShaderNodeMath")
    mult.operation = "MULTIPLY"

    nt.links.new(tex_alb.outputs["Color"], mix_tint.inputs["A"])
    nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Value"])
    nt.links.new(mix_tint.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(ao_ramp.outputs["Result"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(tex_bmp.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(tex_coord.outputs["Generated"], sep_xyz.inputs["Vector"])
    nt.links.new(sep_xyz.outputs["Y"], map_range.inputs["Value"])
    nt.links.new(map_range.outputs["Result"], mult.inputs[0])
    nt.links.new(val_node.outputs[0], mult.inputs[1])
    nt.links.new(mult.outputs["Value"], bsdf.inputs["Emission Strength"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_wood_lacquer_material(name: str) -> bpy.types.Material:
    """Mirror-black high-gloss concert grand polyester lacquer with smooth upper fade into the dark note stage."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.005, 0.005, 0.006, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.055
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 1.0
        bsdf.inputs["Coat Roughness"].default_value = 0.025
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.68

    # Smooth linear fade at top rear of fallboard (Y = 0.205 -> 0.220) so upper edge melts cleanly into pure black
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_pos = nt.nodes.new("ShaderNodeSeparateXYZ")
    top_fade = nt.nodes.new("ShaderNodeMapRange")
    top_fade.interpolation_type = "LINEAR"
    top_fade.clamp = True
    top_fade.inputs["From Min"].default_value = 0.205
    top_fade.inputs["From Max"].default_value = 0.220
    top_fade.inputs["To Min"].default_value = 1.0
    top_fade.inputs["To Max"].default_value = 0.0

    black_void = nt.nodes.new("ShaderNodeEmission")
    black_void.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    black_void.inputs["Strength"].default_value = 0.0

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(geom.outputs["Position"], sep_pos.inputs["Vector"])
    nt.links.new(sep_pos.outputs["Y"], top_fade.inputs["Value"])
    nt.links.new(top_fade.outputs["Result"], mix_sh.inputs["Fac"])
    nt.links.new(black_void.outputs["Emission"], mix_sh.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_felt_material(name: str) -> bpy.types.Material:
    """Textured crimson wool damper felt."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.96
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.02
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.55

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (18.0, 18.0, 18.0)
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    tex_alb = _add_pbr_tex(nt, TEXTURE_DIR / "felt_albedo.png", mapping, "sRGB")
    tex_bmp = _add_pbr_tex(nt, TEXTURE_DIR / "felt_bump.png", mapping, "Non-Color")
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.0012
    nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_bmp.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_lacquer_material(name: str, color: tuple[float, float, float], roughness: float = 0.12, coat: float = 0.9) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.05
    return mat


def create_tapered_black_key_mesh(name: str, w_bot: float, w_top: float, length: float, height: float) -> bpy.types.Mesh:
    """Create a realistic Steinway-style tapered trapezoidal black key mesh with sloped front."""
    bm = bmesh.new()
    hb = w_bot * 0.5
    ht = w_top * 0.5
    y0 = -length
    y_front_top = -length + 0.012
    y1 = 0.0

    # Bottom rectangle (z = -height)
    v_b0 = bm.verts.new((-hb, y0, -height))
    v_b1 = bm.verts.new((hb, y0, -height))
    v_b2 = bm.verts.new((hb, y1, -height))
    v_b3 = bm.verts.new((-hb, y1, -height))

    # Tapered top rectangle (z = 0, sloped front)
    v_t0 = bm.verts.new((-ht, y_front_top, 0.0))
    v_t1 = bm.verts.new((ht, y_front_top, 0.0))
    v_t2 = bm.verts.new((ht, y1, 0.0))
    v_t3 = bm.verts.new((-ht, y1, 0.0))

    bm.faces.new((v_t0, v_t1, v_t2, v_t3))
    bm.faces.new((v_b3, v_b2, v_b1, v_b0))
    bm.faces.new((v_b0, v_b1, v_t1, v_t0))
    bm.faces.new((v_b1, v_b2, v_t2, v_t1))
    bm.faces.new((v_b2, v_b3, v_t3, v_t2))
    bm.faces.new((v_b3, v_b0, v_t0, v_t3))

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_88_key_piano(
    impact_rgb: tuple[float, float, float] = (0.58, 0.28, 1.00),
    brand: str = "PAUL",
) -> dict[int, tuple[bpy.types.Object, bpy.types.Material, bool]]:
    """Build mirror-lacquer PAUL concert piano with beveled keys, left OLED inlay, right knob/fader, and crimson felt."""
    col = bpy.data.collections.new("Piano88")
    bpy.context.scene.collection.children.link(col)

    white_pitches = [p for p in range(MIDI_MIN, MIDI_MAX + 1) if (p % 12) not in BLACK_PC]
    total_w = len(white_pitches) * WHITE_KEY_PITCH_M
    x_start = -total_w * 0.5 + WHITE_KEY_PITCH_M * 0.5

    case_mat = make_wood_lacquer_material("PianoBlackLacquer")
    brass_mat = make_lacquer_material("ChampagneGold", (0.78, 0.60, 0.30), roughness=0.34, coat=0.15)
    brass_bsdf = brass_mat.node_tree.nodes["Principled BSDF"]
    brass_bsdf.inputs["Metallic"].default_value = 0.72
    brass_bsdf.inputs["Emission Color"].default_value = (0.78, 0.60, 0.30, 1.0)
    brass_bsdf.inputs["Emission Strength"].default_value = 0.06
    chrome_mat = make_lacquer_material("DarkChromeTrim", (0.28, 0.29, 0.31), roughness=0.26, coat=0.35)
    chrome_mat.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.92
    oled_mat = make_lacquer_material("CheekOLEDGlass", (0.012, 0.014, 0.018), roughness=0.05, coat=0.95)
    felt_mat = make_felt_material("CrimsonFelt")
    backdrop_mat = make_lacquer_material("PureBlackStage", (0.0, 0.0, 0.0), roughness=1.0, coat=0.0)
    backdrop_mat.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.0

    def add_box(
        name: str,
        size: tuple[float, float, float],
        loc: tuple[float, float, float],
        mat: bpy.types.Material,
        bevel_w: float = 0.0,
    ) -> bpy.types.Object:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = size
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        if bevel_w > 0:
            bev = obj.modifiers.new("Bevel", "BEVEL")
            bev.width = bevel_w
            bev.segments = 3
        obj.data.materials.append(mat)
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
        return obj

    # Mirror-lacquer chassis matching PAUL reference piano with recessed keybed shadow trench
    add_box("StageFloor", (3.5, 3.0, 0.02), (0.0, 0.0, -0.055), backdrop_mat)
    add_box("KeybedBase", (total_w + 0.088, WHITE_KEY_LEN_M + 0.082, 0.024), (0.0, WHITE_KEY_LEN_M * 0.5 + 0.008, -0.028), backdrop_mat)
    add_box("FallboardBack", (total_w + 0.088, 0.064, 0.052), (0.0, WHITE_KEY_LEN_M + 0.032, 0.011), case_mat, bevel_w=0.0035)
    add_box("KeyslipFront", (total_w + 0.088, 0.015, 0.024), (0.0, -0.013, -0.007), case_mat, bevel_w=0.0020)
    add_box("FallboardDividerTrim", (total_w + 0.008, 0.0018, 0.0022), (0.0, WHITE_KEY_LEN_M + 0.0015, 0.012), chrome_mat)
    add_box("BackFeltStrip", (total_w + 0.004, 0.0055, 0.011), (0.0, WHITE_KEY_LEN_M - 0.001, 0.003), felt_mat)

    cheek_w = 0.038
    cx_left = -total_w * 0.5 - cheek_w * 0.5 - 0.002
    cx_right = total_w * 0.5 + cheek_w * 0.5 + 0.002
    add_box("CheekLeft", (cheek_w, WHITE_KEY_LEN_M + 0.044, 0.040), (cx_left, WHITE_KEY_LEN_M * 0.5 + 0.010, 0.004), case_mat, bevel_w=0.003)
    add_box("CheekRight", (cheek_w, WHITE_KEY_LEN_M + 0.044, 0.040), (cx_right, WHITE_KEY_LEN_M * 0.5 + 0.010, 0.004), case_mat, bevel_w=0.003)

    # Subtle left cheek OLED glass inlay + right cheek rotary knob & slider (clean Z clearance above cheeks)
    add_box("CheekLeftBezel", (0.026, 0.036, 0.002), (cx_left, WHITE_KEY_LEN_M - 0.028, 0.0246), chrome_mat, bevel_w=0.0005)
    add_box("CheekLeftOLED", (0.023, 0.033, 0.0025), (cx_left, WHITE_KEY_LEN_M - 0.028, 0.0252), oled_mat)
    add_box("CheekRightSlider", (0.005, 0.036, 0.002), (cx_right, 0.055, 0.0248), chrome_mat)
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.0048, depth=0.006, location=(cx_right, 0.108, 0.0265))
    knob = bpy.context.active_object
    knob.name = "CheekRightKnob"
    knob.data.materials.append(chrome_mat)
    for c in list(knob.users_collection):
        c.objects.unlink(knob)
    col.objects.link(knob)

    # Centered wide-tracked brushed-gold serif lettering ("P   A   U   L") strictly above FallboardBack (Z=0.0376 > 0.0370)
    clean_brand = "   ".join(list(brand.strip().upper())) if brand.strip() else ""
    if clean_brand:
        bpy.ops.object.text_add(location=(0.0, WHITE_KEY_LEN_M + 0.030, 0.0376), rotation=(0.0, 0.0, 0.0))
        txt_obj = bpy.context.active_object
        txt_obj.name = "FallboardBrandText"
        txt_obj.data.body = clean_brand
        txt_obj.data.align_x = "CENTER"
        txt_obj.data.align_y = "CENTER"
        txt_obj.data.size = 0.021
        txt_obj.data.extrude = 0.0003
        font_p = Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf")
        if font_p.exists():
            txt_obj.data.font = bpy.data.fonts.load(str(font_p), check_existing=True)
        txt_obj.data.materials.append(brass_mat)
        for c in list(txt_obj.users_collection):
            c.objects.unlink(txt_obj)
        col.objects.link(txt_obj)

    keys: dict[int, tuple[bpy.types.Object, bpy.types.Material, bool]] = {}
    white_x: dict[int, float] = {}

    for idx, p in enumerate(white_pitches):
        kx = x_start + idx * WHITE_KEY_PITCH_M
        white_x[p] = kx
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(kx, WHITE_KEY_LEN_M - WHITE_KEY_LEN_M * 0.5, -0.010))
        obj = bpy.context.active_object
        obj.name = f"Key_{p:03d}"
        obj.scale = (WHITE_KEY_WIDTH_M, WHITE_KEY_LEN_M, 0.020)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        bpy.context.scene.cursor.location = Vector((kx, WHITE_KEY_LEN_M, -0.005))
        bpy.ops.object.origin_set(type="ORIGIN_CURSOR")

        bev = obj.modifiers.new("Bevel", "BEVEL")
        bev.width = 0.0009
        bev.segments = 2

        mat = make_key_material(f"MatKey_{p}", is_black=False, impact_rgb=impact_rgb, pitch=p)
        obj.data.materials.append(mat)
        obj.rotation_mode = "XYZ"
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
        keys[p] = (obj, mat, False)

    for p in range(MIDI_MIN, MIDI_MAX + 1):
        pc = p % 12
        if pc in BLACK_PC:
            kx = white_x[p - 1] + BLACK_OFFSET_RATIO[pc] * WHITE_KEY_PITCH_M
            mesh = create_tapered_black_key_mesh(f"MeshKey_{p}", BLACK_KEY_WIDTH_M, BLACK_KEY_WIDTH_M * 0.74, BLACK_KEY_LEN_M, 0.016)
            obj = bpy.data.objects.new(f"Key_{p:03d}", mesh)
            obj.location = Vector((kx, WHITE_KEY_LEN_M, BLACK_KEY_HEIGHT_M))
            bev = obj.modifiers.new("Bevel", "BEVEL")
            bev.width = 0.0011
            bev.segments = 2

            mat = make_key_material(f"MatKey_{p}", is_black=True, impact_rgb=impact_rgb, pitch=p)
            obj.data.materials.append(mat)
            obj.rotation_mode = "XYZ"
            col.objects.link(obj)
            keys[p] = (obj, mat, True)

    bpy.context.scene.cursor.location = (0.0, 0.0, 0.0)
    return keys


def setup_hand_ik_rig() -> dict:
    """Attach clean IK targets & anatomical finger rotation limits to Human.rig."""
    rig = bpy.data.objects["Human.rig"]
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for side in ("L", "R"):
        eb = rig.data.edit_bones[f"lowerarm01.{side}"]
        eb.use_connect = False
        eb.parent = None
    bpy.ops.object.mode_set(mode="OBJECT")

    pb = rig.pose.bones
    targets = {"wrist": {}, "elbow": {}, "tips": {}}
    bpy.context.view_layer.update()

    for side in ("L", "R"):
        lo1 = pb[f"lowerarm01.{side}"]
        lo1_pos = (rig.matrix_world @ lo1.head).copy()
        elb_empty = bpy.data.objects.new(f"IK_Elbow_{side}", None)
        elb_empty.location = lo1_pos
        bpy.context.scene.collection.objects.link(elb_empty)
        targets["elbow"][side] = (elb_empty, lo1_pos.copy())

        c_elb = lo1.constraints.new("COPY_LOCATION")
        c_elb.target = elb_empty

        wr_bone = pb[f"wrist.{side}"]
        wr_pos = (rig.matrix_world @ wr_bone.head).copy()
        wr_rot = (rig.matrix_world @ wr_bone.matrix).to_quaternion()

        wr_target = bpy.data.objects.new(f"IK_Wrist_{side}", None)
        wr_target.location = wr_pos
        wr_target.rotation_mode = "QUATERNION"
        wr_target.rotation_quaternion = wr_rot
        bpy.context.scene.collection.objects.link(wr_target)
        targets["wrist"][side] = (wr_target, wr_pos.copy(), wr_rot.copy())

        lo2 = pb[f"lowerarm02.{side}"]
        c_arm = lo2.constraints.new("IK")
        c_arm.target = wr_target
        c_arm.pole_target = None
        c_arm.chain_count = 2
        c_arm.use_tail = True

        c_wr = wr_bone.constraints.new("COPY_ROTATION")
        c_wr.target = wr_target
        c_wr.target_space = "WORLD"
        c_wr.owner_space = "WORLD"

        targets["tips"][side] = {}
        for fi in range(1, 6):
            tip_bone = pb[f"finger{fi}-3.{side}"]
            tip_pos = (rig.matrix_world @ tip_bone.tail).copy()
            t_empty = bpy.data.objects.new(f"IK_Tip_{side}_{fi}", None)
            t_empty.location = tip_pos
            bpy.context.scene.collection.objects.link(t_empty)
            targets["tips"][side][fi] = t_empty

            # Zero ik_stretch + tight backward extension limits prevent any finger ballooning/folding
            if fi > 1:
                fb1 = pb[f"finger{fi}-1.{side}"]
                fb1.lock_ik_y = True
                fb1.use_ik_limit_x = True
                fb1.ik_min_x = math.radians(-14)
                fb1.ik_max_x = math.radians(72)
                fb1.use_ik_limit_z = True
                spread = 22 if fi == 5 else (16 if fi == 2 else 13)
                fb1.ik_min_z = math.radians(-spread)
                fb1.ik_max_z = math.radians(spread)
                fb1.ik_stretch = 0.0

                fb2 = pb[f"finger{fi}-2.{side}"]
                fb2.lock_ik_y = True
                fb2.lock_ik_z = True
                fb2.use_ik_limit_x = True
                fb2.ik_min_x = math.radians(-14)
                fb2.ik_max_x = math.radians(72)
                fb2.ik_stretch = 0.0

                fb3 = pb[f"finger{fi}-3.{side}"]
                fb3.lock_ik_y = True
                fb3.lock_ik_z = True
                fb3.use_ik_limit_x = True
                fb3.ik_min_x = math.radians(-58)
                fb3.ik_max_x = math.radians(18)
                fb3.ik_stretch = 0.0
            else:
                pb[f"finger1-1.{side}"].ik_stretch = 0.0
                pb[f"finger1-2.{side}"].ik_stretch = 0.0
                pb[f"finger1-3.{side}"].ik_stretch = 0.0

            c_tip = tip_bone.constraints.new("IK")
            c_tip.target = t_empty
            c_tip.chain_count = 3
            c_tip.use_tail = True

    return {"rig": rig, **targets}


def animate_scene(plan_path: Path, keys: dict, rig_info: dict | None, impact_rgb: tuple[float, float, float] = (0.58, 0.28, 1.00)) -> None:
    plan = json.loads(plan_path.read_text())
    scene = bpy.context.scene
    scene.render.fps = plan["fps"]
    scene.frame_start = 0
    scene.frame_end = plan["n_frames"] - 1

    has_impact = any(c > 0.0 for c in impact_rgb)

    # Animate all 88 keys (depression angle + Y-gradient glow)
    for pitch_str, arr in plan["key_press"].items():
        pitch = int(pitch_str)
        if pitch not in keys:
            continue
        obj, mat, is_black = keys[pitch]
        val_node = mat.node_tree.nodes["KeyGlowAmount"]
        em_inp = val_node.outputs[0]
        max_angle = math.radians(-5.0 if not is_black else -5.4)
        max_emit = (1.45 if not is_black else 1.15) if has_impact else 0.0

        n_arr = len(arr)
        for frame_idx, v in enumerate(arr):
            prev_z = arr[frame_idx - 1] if frame_idx > 0 else 0.0
            next_z = arr[frame_idx + 1] if frame_idx + 1 < n_arr else 0.0
            if v > 0.0 or prev_z > 0.0 or next_z > 0.0 or frame_idx == 0 or frame_idx == n_arr - 1:
                obj.rotation_euler.x = max_angle * v
                obj.keyframe_insert(data_path="rotation_euler", index=0, frame=frame_idx)
                em_inp.default_value = max_emit * v
                em_inp.keyframe_insert(data_path="default_value", frame=frame_idx)

        for action_owner in (obj.animation_data, mat.node_tree.animation_data):
            if action_owner and action_owner.action:
                for fc in action_owner.action.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "LINEAR"

    # Animate wrists, elbow anchors, and fingertip IK targets when hand rig is present
    if rig_info is not None:
        for side in ("L", "R"):
            wr_empty, wr_rest, wr_rot_rest = rig_info["wrist"][side]
            elb_empty, elb_rest = rig_info["elbow"][side]
            wr_traj = plan["hands"][side]["wrist"]
            wr_roll = plan["hands"][side].get("wrist_roll", [0.0] * len(wr_traj))

            for frame_idx, (wx, wy, wz) in enumerate(wr_traj):
                wr_empty.location = (wx, wy, wz)
                wr_empty.keyframe_insert(data_path="location", frame=frame_idx)

                roll_rad, pitch_rad = wr_roll[frame_idx] if isinstance(wr_roll[frame_idx], (list, tuple)) else (wr_roll[frame_idx], 0.0)
                q_delta = Euler((pitch_rad, roll_rad, 0.0), "XYZ").to_quaternion()
                wr_empty.rotation_quaternion = q_delta @ wr_rot_rest
                wr_empty.keyframe_insert(data_path="rotation_quaternion", frame=frame_idx)

                dx = wx - wr_rest.x
                dy = wy - wr_rest.y
                elb_empty.location = (elb_rest.x + dx * 0.94, elb_rest.y + dy * 0.72, elb_rest.z)
                elb_empty.keyframe_insert(data_path="location", frame=frame_idx)

            for fi in range(1, 6):
                tip_empty = rig_info["tips"][side][fi]
                tip_traj = plan["hands"][side]["tips"][str(fi)]
                for frame_idx, (tx, ty, tz) in enumerate(tip_traj):
                    tip_empty.location = (tx, ty, tz)
                    tip_empty.keyframe_insert(data_path="location", frame=frame_idx)

    # Scene lighting comes SOLELY from the falling note bars & active key impacts
    light_rgb = (
        tuple(round(0.80 * c + 0.20 * w, 3) for c, w in zip(impact_rgb, (1.0, 0.96, 0.90)))
        if has_impact
        else (0.86, 0.90, 1.00)
    )

    impact_lights = []
    for idx_l in range(8):
        bpy.ops.object.light_add(type="POINT", location=(0.0, 0.125, 0.068))
        l_obj = bpy.context.active_object
        l_obj.name = f"ImpactLight_{idx_l}"
        l_obj.data.color = light_rgb
        l_obj.data.energy = 0.0
        l_obj.data.shadow_soft_size = 0.016
        l_obj.data.use_shadow = True
        l_obj.visible_glossy = False
        impact_lights.append(l_obj)

    fall_lights = []
    for idx_f in range(6):
        bpy.ops.object.light_add(type="AREA", location=(0.0, 0.20, 0.095))
        fl_obj = bpy.context.active_object
        fl_obj.name = f"FallingNoteLight_{idx_f}"
        fl_obj.data.shape = "RECTANGLE"
        fl_obj.data.size = 0.036
        fl_obj.data.size_y = 0.09
        fl_obj.data.color = light_rgb
        fl_obj.data.energy = 0.0
        if hasattr(fl_obj.data, "spread"):
            fl_obj.data.spread = math.radians(120)
        fl_obj.data.use_shadow = True
        fl_obj.visible_glossy = False
        fall_lights.append(fl_obj)

    fps = plan["fps"]
    notes = plan["notes"]
    for frame_idx in range(plan["n_frames"]):
        t = frame_idx / fps

        # Active & decaying note strikes bathe nearby keys in falling-note glow
        active_hits = []
        for n in notes:
            if n["pitch"] not in keys:
                continue
            if (n["start"] - 0.03) <= t <= (n["end"] + 0.18):
                att = min(1.0, max(0.0, (t - (n["start"] - 0.03)) / 0.04))
                rel = 1.0 if t <= n["end"] else max(0.0, 1.0 - (t - n["end"]) / 0.18)
                active_hits.append((n, att * rel))
        active_hits.sort(key=lambda item: item[0]["pitch"])
        if len(active_hits) > 8:
            step = len(active_hits) / 8.0
            active_hits = [active_hits[int(k * step)] for k in range(8)]
        for idx_l, l_obj in enumerate(impact_lights):
            if idx_l < len(active_hits):
                n, env = active_hits[idx_l]
                kx = keys[n["pitch"]][0].location.x
                vel_f = 0.65 + 0.55 * (n["velocity"] / 127.0)
                l_obj.location = (kx, 0.125, 0.068)
                l_obj.data.energy = 0.90 * vel_f * env
            else:
                l_obj.data.energy = 0.0
            l_obj.keyframe_insert(data_path="location", frame=frame_idx)
            l_obj.data.keyframe_insert(data_path="energy", frame=frame_idx)

        # Upcoming falling bars cast creeping glow onto fallboard & keys before impact
        upcoming = [
            n for n in notes
            if n["pitch"] in keys and 0.0 < (n["start"] - t) <= 1.35
        ]
        upcoming.sort(key=lambda n: n["start"] - t)
        for idx_f, fl_obj in enumerate(fall_lights):
            if idx_f < len(upcoming):
                n = upcoming[idx_f]
                dt = n["start"] - t
                kx = keys[n["pitch"]][0].location.x
                y_bar = min(0.28, 0.153 + 0.345 * (dt / 2.4) + 0.015)
                fl_obj.location = (kx, y_bar, 0.095)
                direction = Vector((kx, 0.065, 0.015)) - fl_obj.location
                fl_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
                vel_f = 0.65 + 0.55 * (n["velocity"] / 127.0)
                prox = (1.0 - dt / 1.35) ** 1.4
                fl_obj.data.energy = 0.48 * vel_f * prox
            else:
                fl_obj.data.energy = 0.0
            fl_obj.keyframe_insert(data_path="location", frame=frame_idx)
            fl_obj.keyframe_insert(data_path="rotation_euler", frame=frame_idx)
            fl_obj.data.keyframe_insert(data_path="energy", frame=frame_idx)


def setup_camera_and_lighting(res_x: int, res_y: int, samples: int, border_only: bool, engine: str = "EEVEE", no_hands: bool = False) -> None:
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("PitchBlackRoom")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0

    # Top-down camera framing PAUL piano edge-to-edge (cam_y=0.250 puts piano in lower third with 63% falling-note sky)
    cam_y = 0.250 if no_hands else 0.135
    bpy.ops.object.camera_add(location=(0.0, cam_y, 1.820), rotation=(0.0, 0.0, 0.0))
    cam = bpy.context.active_object
    cam.data.lens = 50.0
    cam.data.clip_start = 0.05
    cam.data.clip_end = 10.0
    scene.camera = cam

    # Zero overhead/studio lights: illumination comes strictly from FallingNoteLight_* & ImpactLight_*

    if engine.upper() == "CYCLES":
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 3
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.cycles.transmission_bounces = 0
        scene.cycles.volume_bounces = 0
        scene.cycles.transparent_max_bounces = 2
    else:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        scene.eevee.taa_render_samples = samples
        scene.eevee.use_raytracing = False
        if hasattr(scene.eevee, "shadow_resolution_scale"):
            scene.eevee.shadow_resolution_scale = 2.0
        if hasattr(scene.eevee, "shadow_ray_count"):
            scene.eevee.shadow_ray_count = 1
        if hasattr(scene.eevee, "shadow_step_count"):
            scene.eevee.shadow_step_count = 6

    # Filmic contrast curve, NO global bloom so cuffs & keys never look washed-out or glowing
    scene.view_settings.view_transform = "AgX" if "AgX" in [e.identifier for e in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
    scene.view_settings.look = "Medium High Contrast" if "Medium High Contrast" in [e.identifier for e in scene.view_settings.bl_rna.properties["look"].enum_items] else "None"
    scene.use_nodes = False

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    if border_only:
        scene.render.use_border = True
        scene.render.use_crop_to_border = False
        scene.render.border_min_x = 0.0
        scene.render.border_max_x = 1.0
        scene.render.border_min_y = 0.0
        scene.render.border_max_y = 0.50 if no_hands else 0.64


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hand-blend", default="none")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--out-blend", default=None)
    parser.add_argument("--render-dir", default=None)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=-1)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--frames", default=None)
    parser.add_argument("--res-x", type=int, default=1280)
    parser.add_argument("--res-y", type=int, default=720)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--engine", default="EEVEE", choices=["EEVEE", "CYCLES"])
    parser.add_argument("--impact-light", default="gold", choices=list(IMPACT_PALETTES.keys()))
    parser.add_argument("--brand", default="PAUL")
    parser.add_argument("--no-hands", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])

    impact_rgb = IMPACT_PALETTES[args.impact_light]
    no_hands = args.no_hands or args.hand_blend.lower() == "none"
    if no_hands:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        rig_info = None
    else:
        bpy.ops.wm.open_mainfile(filepath=args.hand_blend)
        rig_info = setup_hand_ik_rig()
    keys = build_88_key_piano(impact_rgb=impact_rgb, brand=args.brand)
    animate_scene(Path(args.plan), keys, rig_info, impact_rgb=impact_rgb)
    setup_camera_and_lighting(args.res_x, args.res_y, args.samples, border_only=True, engine=args.engine, no_hands=no_hands)

    if args.out_blend:
        Path(args.out_blend).parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=args.out_blend)
        print(f"Saved animated scene -> {args.out_blend}")

    if args.render_dir:
        out_dir = Path(args.render_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        scene = bpy.context.scene
        if args.frames:
            frame_list = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
        else:
            end_f = args.end_frame if args.end_frame >= 0 else scene.frame_end
            frame_list = list(range(args.start_frame, end_f + 1, args.step))
        for f in frame_list:
            scene.frame_set(f)
            scene.render.filepath = str(out_dir / f"frame_{f:05d}.png")
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
