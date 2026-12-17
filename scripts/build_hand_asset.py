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


import numpy as np


def _value_noise_3d(pts: np.ndarray, freq: float, seed: int) -> np.ndarray:
    """Fast deterministic hash-lattice 3D smooth value noise in [0, 1] for seam-free skin micro-detail."""
    p = pts * freq
    i0 = np.floor(p).astype(np.int32)
    f = p - i0
    u = f * f * (3.0 - 2.0 * f)

    def h(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
        n = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 1597334677) & 0x7FFFFFFF
        n = (n ^ (n >> 13)) * 1274126177
        return ((n ^ (n >> 16)) & 0xFFFF).astype(np.float32) / 65535.0

    x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    c00 = h(x0, y0, z0) * (1 - ux) + h(x1, y0, z0) * ux
    c10 = h(x0, y1, z0) * (1 - ux) + h(x1, y1, z0) * ux
    c01 = h(x0, y0, z1) * (1 - ux) + h(x1, y0, z1) * ux
    c11 = h(x0, y1, z1) * (1 - ux) + h(x1, y1, z1) * ux
    return (c00 * (1 - uy) + c10 * uy) * (1 - uz) + (c01 * (1 - uy) + c11 * uy) * uz


def _seg_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance and [0, 1] projection parameter from N points to segment a->b."""
    ab = b - a
    ab2 = float(np.dot(ab, ab)) + 1e-12
    t = np.clip(np.dot(pts - a, ab) / ab2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1), t


def _save_blender_png(arr: np.ndarray, path: Path, srgb: bool = True) -> None:
    """Save HxWx3 float32 [0,1] image natively via Blender Image API (zero PIL dependency)."""
    h, w = arr.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(arr, 0.0, 1.0)
    # Blender Image pixels are bottom-up along Y
    rgba_flip = rgba[::-1, :, :]
    img = bpy.data.images.new(path.stem, width=w, height=h, alpha=False)
    img.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    img.pixels.foreach_set(rgba_flip.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def bake_anatomical_hand_maps(basemesh: bpy.types.Object, rig: bpy.types.Object, tex_dir: Path, size: int = 1536) -> tuple[Path, Path, Path]:
    """Bake 1536x1536 bone-aligned photoreal skin albedo, vein/tendon/crease bump, and oil roughness maps."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    bpy.context.view_layer.update()

    # Read rest world positions, normals, and UVs per corner
    me = basemesh.data
    me.calc_loop_triangles()
    mw = basemesh.matrix_world
    rot_m = mw.to_3x3()
    uv_data = me.uv_layers.active.data

    pos_map = np.zeros((size, size, 3), dtype=np.float32)
    norm_map = np.zeros((size, size, 3), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)

    verts_w = np.array([mw @ v.co for v in me.vertices], dtype=np.float32)
    norms_w = np.array([(rot_m @ v.normal).normalized() for v in me.vertices], dtype=np.float32)

    for tri in me.loop_triangles:
        vi = tri.vertices
        li = tri.loops
        uv0 = uv_data[li[0]].uv
        uv1 = uv_data[li[1]].uv
        uv2 = uv_data[li[2]].uv
        x0, y0 = uv0.x * (size - 1), (1.0 - uv0.y) * (size - 1)
        x1, y1 = uv1.x * (size - 1), (1.0 - uv1.y) * (size - 1)
        x2, y2 = uv2.x * (size - 1), (1.0 - uv2.y) * (size - 1)

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue

        xmin = max(0, int(math.floor(min(x0, x1, x2))))
        xmax = min(size - 1, int(math.ceil(max(x0, x1, x2))))
        ymin = max(0, int(math.floor(min(y0, y1, y2))))
        ymax = min(size - 1, int(math.ceil(max(y0, y1, y2))))
        if xmax < xmin or ymax < ymin:
            continue

        gx, gy = np.meshgrid(np.arange(xmin, xmax + 1, dtype=np.float32), np.arange(ymin, ymax + 1, dtype=np.float32))
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not np.any(inside):
            continue

        iy, ix = np.where(inside)
        bw0, bw1, bw2 = w0[iy, ix, None], w1[iy, ix, None], w2[iy, ix, None]
        py = ymin + iy
        px = xmin + ix
        pos_map[py, px] = bw0 * verts_w[vi[0]] + bw1 * verts_w[vi[1]] + bw2 * verts_w[vi[2]]
        n_interp = bw0 * norms_w[vi[0]] + bw1 * norms_w[vi[1]] + bw2 * norms_w[vi[2]]
        n_len = np.linalg.norm(n_interp, axis=1, keepdims=True) + 1e-8
        norm_map[py, px] = n_interp / n_len
        mask[py, px] = True

    # UV island seam bleed padding (8 px outward propagation)
    for _ in range(8):
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            src_y = slice(max(0, -dy), size - max(0, dy))
            dst_y = slice(max(0, dy), size - max(0, -dy))
            src_x = slice(max(0, -dx), size - max(0, dx))
            dst_x = slice(max(0, dx), size - max(0, -dx))
            fill = (~mask[dst_y, dst_x]) & mask[src_y, src_x]
            if np.any(fill):
                pos_map[dst_y, dst_x][fill] = pos_map[src_y, src_x][fill]
                norm_map[dst_y, dst_x][fill] = norm_map[src_y, src_x][fill]
                mask[dst_y, dst_x][fill] = True

    my, mx = np.where(mask)
    pts = pos_map[my, mx]
    nrm = norm_map[my, mx]

    # Collect exact rest-pose anatomical bone joints
    rmw = rig.matrix_world
    pb = rig.pose.bones

    def bp(name: str, tail: bool = False) -> np.ndarray:
        v = rmw @ (pb[name].tail if tail else pb[name].head)
        return np.array([v.x, v.y, v.z], dtype=np.float32)

    dorsal = np.clip((nrm[:, 2] + 0.12) / 0.78, 0.0, 1.0)
    palm_side = np.clip((-nrm[:, 2] + 0.15) / 0.70, 0.0, 1.0)

    tendon_ridge = np.zeros(len(pts), dtype=np.float32)
    gutter_shade = np.zeros(len(pts), dtype=np.float32)
    vein_field = np.zeros(len(pts), dtype=np.float32)
    crease_val = np.zeros(len(pts), dtype=np.float32)
    knuckle_blush = np.zeros(len(pts), dtype=np.float32)

    # Organic wiggle noise for natural non-CAD curves on tendons & branching veins
    wiggle_x = (_value_noise_3d(pts, 46.0, 101) - 0.5) * 0.0038
    wiggle_y = (_value_noise_3d(pts, 46.0, 202) - 0.5) * 0.0038
    pts_wiggle = pts.copy()
    pts_wiggle[:, 0] += wiggle_x
    pts_wiggle[:, 1] += wiggle_y

    for side in ("L", "R"):
        sgn = -1.0 if side == "L" else 1.0
        is_side = (pts[:, 0] < 0.0) if side == "L" else (pts[:, 0] > 0.0)
        if not np.any(is_side):
            continue

        wr = bp(f"wrist.{side}")
        mcps = {fi: bp(f"finger{fi}-1.{side}") for fi in range(1, 6)}
        pips = {fi: bp(f"finger{fi}-2.{side}") for fi in range(1, 6)}
        dips = {fi: bp(f"finger{fi}-3.{side}") for fi in range(1, 6)}
        tips = {fi: bp(f"finger{fi}-3.{side}", tail=True) for fi in range(1, 6)}

        # Pronounced mature extensor tendons & lean inter-metacarpal hollows
        for fi in range(2, 6):
            frac_x = (fi - 3.3) * 0.0075 * sgn
            t_start = wr + np.array([frac_x, -0.008, 0.006], dtype=np.float32)
            t_end = mcps[fi] + (pips[fi] - mcps[fi]) * 0.28 + np.array([0.0, 0.0, 0.004], dtype=np.float32)
            d, t = _seg_dist(pts_wiggle, t_start, t_end)
            end_fade = np.maximum(0.0, np.sin(np.clip(t, 0.0, 1.0) * math.pi)) ** 0.40
            ridge = np.exp(-(d / 0.0028) ** 2) * end_fade * dorsal
            gutter = np.exp(-((d - 0.0056) / 0.0032) ** 2) * end_fade * dorsal * np.clip(1.0 - t * 0.20, 0.0, 1.0)
            tendon_ridge = np.maximum(tendon_ridge, np.where(is_side, ridge, 0.0))
            gutter_shade = np.maximum(gutter_shade, np.where(is_side, gutter, 0.0))

        # Thumb extensor tendon
        d_th, t_th = _seg_dist(pts_wiggle, wr + np.array([0.015 * (-sgn), 0.0, 0.0], dtype=np.float32), pips[1])
        tendon_ridge = np.maximum(
            tendon_ridge,
            np.where(is_side, np.exp(-(d_th / 0.0028) ** 2) * np.maximum(0.0, np.sin(t_th * math.pi)) * dorsal, 0.0),
        )

        # Prominent branching mature dorsal veins across wrist & dorsum
        wr_c = wr + np.array([0.0, -0.044, 0.010], dtype=np.float32)
        dors_mid = (mcps[2] + mcps[4]) * 0.5 + np.array([0.0, -0.028, 0.008], dtype=np.float32)
        if side == "L":
            vein_paths = [
                (wr_c + np.array([-0.012, 0.0, 0.0]), wr + np.array([-0.005, 0.028, 0.008]), 0.0035),
                (wr + np.array([-0.005, 0.028, 0.008]), (mcps[3] + mcps[4]) * 0.5 + np.array([0.0, -0.010, 0.005]), 0.0030),
                (wr + np.array([0.015, 0.002, 0.008]), (mcps[2] + mcps[3]) * 0.5 + np.array([0.0, -0.006, 0.005]), 0.0032),
                ((mcps[2] + mcps[3]) * 0.5 + np.array([0.0, -0.020, 0.006]), mcps[2] + np.array([-0.004, -0.004, 0.005]), 0.0025),
                (dors_mid, mcps[5] + np.array([0.004, -0.016, 0.005]), 0.0026),
                (wr + np.array([0.020, 0.012, 0.004]), mcps[1] + np.array([0.002, -0.006, 0.006]), 0.0026),
            ]
        else:
            vein_paths = [
                (wr_c + np.array([0.008, 0.0, 0.0]), wr + np.array([0.010, 0.034, 0.008]), 0.0035),
                (wr + np.array([0.010, 0.034, 0.008]), (mcps[3] + mcps[4]) * 0.5 + np.array([0.002, -0.006, 0.005]), 0.0030),
                (wr + np.array([-0.016, 0.006, 0.008]), (mcps[2] + mcps[3]) * 0.5 + np.array([-0.002, -0.012, 0.005]), 0.0032),
                ((mcps[3] + mcps[4]) * 0.5 + np.array([0.0, -0.022, 0.006]), (mcps[4] + mcps[5]) * 0.5 + np.array([0.0, -0.005, 0.005]), 0.0026),
                (wr + np.array([0.000, 0.020, 0.009]), (mcps[2] + mcps[3]) * 0.5 + np.array([0.003, -0.005, 0.005]), 0.0025),
                (wr + np.array([-0.018, 0.015, 0.005]), mcps[1] + np.array([-0.003, -0.008, 0.006]), 0.0026),
            ]

        for va, vb, vw in vein_paths:
            d_v, t_v = _seg_dist(pts_wiggle, va.astype(np.float32), vb.astype(np.float32))
            v_prof = np.exp(-((d_v / vw) ** 2)) * (0.72 + 0.28 * np.maximum(0.0, np.sin(np.clip(t_v, 0.0, 1.0) * math.pi))) * dorsal
            vein_field = np.maximum(vein_field, np.where(is_side, v_prof, 0.0))

        # Deeper mature knuckle horizontal skin-fold wrinkles & vascularity at MCP, PIP, DIP
        for fi in range(1, 6):
            ax = pips[fi] - mcps[fi]
            ax = ax / (np.linalg.norm(ax) + 1e-8)
            for j_pt, j_rad, freq in ((mcps[fi], 0.0125, 420.0), (pips[fi], 0.0092, 480.0), (dips[fi], 0.0072, 520.0)):
                rel = pts - j_pt[None, :]
                proj = np.dot(rel, ax)
                lat2 = np.sum(rel * rel, axis=1) - proj * proj
                env = np.exp(-((proj / j_rad) ** 2) - lat2 / ((j_rad * 1.30) ** 2)) * dorsal
                folds = np.maximum(0.0, -np.cos((proj + lat2 * 15.0) * freq * 2.0 * math.pi)) ** 1.6
                c_val = env * folds
                crease_val = np.maximum(crease_val, np.where(is_side, c_val, 0.0))
                blush = np.exp(-np.sum(rel * rel, axis=1) / ((j_rad * 1.35) ** 2)) * dorsal
                knuckle_blush = np.maximum(knuckle_blush, np.where(is_side, blush, 0.0))

            tip_dist2 = np.sum((pts - tips[fi][None, :]) ** 2, axis=1)
            tip_blush = np.exp(-tip_dist2 / (0.011 ** 2)) * 0.65
            knuckle_blush = np.maximum(knuckle_blush, np.where(is_side, tip_blush, 0.0))

    # Multi-scale mature epidermis: crepey cross-hatch micro-wrinkles, pores, sun freckles & dorsal hair
    n_macro = _value_noise_3d(pts, 28.0, 11)
    n_med = _value_noise_3d(pts, 95.0, 22)
    n_pores = _value_noise_3d(pts, 240.0, 33)
    n_micro = _value_noise_3d(pts, 460.0, 44)
    n_freckle = np.clip((_value_noise_3d(pts, 145.0, 77) - 0.68) / 0.32, 0.0, 1.0) * dorsal
    cr_pts1 = pts.copy()
    cr_pts1[:, 1] *= 0.45
    cr_pts2 = pts.copy()
    cr_pts2[:, 0] *= 0.45
    crepe = (0.5 * np.abs(_value_noise_3d(cr_pts1, 310.0, 81) - 0.5) + 0.5 * np.abs(_value_noise_3d(cr_pts2, 310.0, 91) - 0.5)) * dorsal
    fuzz_pts = pts.copy()
    fuzz_pts[:, 1] *= 0.25
    n_hair = np.clip((_value_noise_3d(fuzz_pts, 380.0, 55) - 0.72) / 0.28, 0.0, 1.0) * dorsal * np.clip((0.025 - pts[:, 1]) / 0.08, 0.0, 1.0)

    # Mature warm weathered natural human skin tone (non-plastic, rich mid-warm flesh)
    base_ivory = np.array([0.54, 0.35, 0.27], dtype=np.float32)
    warm_tan = np.array([0.41, 0.23, 0.17], dtype=np.float32)
    ruddy_flush = np.array([0.48, 0.21, 0.16], dtype=np.float32)
    vein_col = np.array([0.15, 0.21, 0.24], dtype=np.float32)
    crease_col = np.array([0.25, 0.11, 0.08], dtype=np.float32)

    mottle = np.clip(0.55 * n_macro + 0.45 * n_med, 0.0, 1.0)[:, None]
    col = base_ivory[None, :] * (1.0 - 0.65 * mottle) + warm_tan[None, :] * (0.65 * mottle)
    col *= (1.0 + 0.14 * tendon_ridge[:, None] - 0.26 * gutter_shade[:, None])
    col = col * (1.0 - 0.34 * knuckle_blush[:, None]) + ruddy_flush[None, :] * (0.34 * knuckle_blush[:, None])
    vein_w = 0.62 * np.clip(vein_field, 0.0, 1.0)[:, None]
    col = col * (1.0 - vein_w) + vein_col[None, :] * vein_w
    crease_w = 0.58 * crease_val[:, None]
    col = col * (1.0 - crease_w) + crease_col[None, :] * crease_w
    col *= (1.0 - 0.16 * n_hair[:, None] - 0.10 * n_freckle[:, None] - 0.06 * (1.0 - n_pores[:, None]))
    col = col * (1.0 - 0.08 * palm_side[:, None]) + np.array([0.56, 0.36, 0.31], dtype=np.float32)[None, :] * (0.08 * palm_side[:, None])

    bump = (
        0.48
        + 0.30 * tendon_ridge
        - 0.20 * gutter_shade
        + 0.40 * vein_field
        - 0.40 * crease_val
        - 0.16 * crepe
        + 0.14 * (n_pores - 0.5)
        + 0.08 * (n_micro - 0.5)
        - 0.06 * n_hair
    )

    # Strictly matte dry mature skin roughness (0.68..0.90) -> ZERO glossy plastic/oil reflection
    rough = np.clip(0.74 - 0.06 * tendon_ridge + 0.08 * crease_val + 0.08 * (1.0 - n_pores) + 0.06 * crepe, 0.66, 0.92)

    alb_img = np.zeros((size, size, 3), dtype=np.float32)
    bmp_img = np.full((size, size, 3), 0.48, dtype=np.float32)
    rgh_img = np.full((size, size, 3), 0.42, dtype=np.float32)
    alb_img[my, mx] = np.clip(col, 0.02, 0.98)
    bmp_img[my, mx] = np.clip(bump, 0.0, 1.0)[:, None]
    rgh_img[my, mx] = rough[:, None]

    p_alb = tex_dir / "hand_skin_albedo.png"
    p_bmp = tex_dir / "hand_skin_bump.png"
    p_rgh = tex_dir / "hand_skin_roughness.png"
    _save_blender_png(alb_img, p_alb, srgb=True)
    _save_blender_png(bmp_img, p_bmp, srgb=False)
    _save_blender_png(rgh_img, p_rgh, srgb=False)
    print(f"Baked 1536x1536 anatomical skin/vein/tendon/crease maps ({len(pts)} UV texels) -> {p_alb.name}")
    return p_alb, p_bmp, p_rgh


def _wrap_with_horizontal_wrist_fade(
    nt: bpy.types.NodeTree,
    bsdf_out: bpy.types.NodeSocket,
    out_node: bpy.types.Node,
    y_black: float = -0.135,
    y_full: float = -0.078,
) -> None:
    """Strictly linear horizontal World-Y fade so wrists/cuffs melt into pure black (#000000) with zero forearm visibility."""
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_pos = nt.nodes.new("ShaderNodeSeparateXYZ")
    fade_map = nt.nodes.new("ShaderNodeMapRange")
    fade_map.interpolation_type = "LINEAR"
    fade_map.clamp = True
    fade_map.inputs["From Min"].default_value = y_black
    fade_map.inputs["From Max"].default_value = y_full
    fade_map.inputs["To Min"].default_value = 0.0
    fade_map.inputs["To Max"].default_value = 1.0

    # Zero-specular, zero-emission pitch-black void shader
    black_void = nt.nodes.new("ShaderNodeEmission")
    black_void.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    black_void.inputs["Strength"].default_value = 0.0

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(geom.outputs["Position"], sep_pos.inputs["Vector"])
    nt.links.new(sep_pos.outputs["Y"], fade_map.inputs["Value"])
    nt.links.new(fade_map.outputs["Result"], mix_sh.inputs["Fac"])
    nt.links.new(black_void.outputs["Emission"], mix_sh.inputs[1])
    nt.links.new(bsdf_out, mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out_node.inputs["Surface"])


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


def create_bare_skin_material(
    name: str = "RealHumanSkin",
    skin_maps: tuple[Path, Path, Path] | None = None,
) -> bpy.types.Material:
    """Photorealistic bone-baked human skin with dorsal veins, extensor tendons, knuckle folds, SSS, and wrist fade."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.06
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.0020
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.28, 0.16)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.10
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.10
        bsdf.inputs["Sheen Roughness"].default_value = 0.85

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")

    if skin_maps is not None:
        p_alb, p_bmp, p_rgh = skin_maps
        tex_alb = nt.nodes.new("ShaderNodeTexImage")
        img_a = bpy.data.images.load(str(p_alb), check_existing=True)
        img_a.colorspace_settings.name = "sRGB"
        img_a.pack()
        tex_alb.image = img_a

        tex_bmp = nt.nodes.new("ShaderNodeTexImage")
        img_b = bpy.data.images.load(str(p_bmp), check_existing=True)
        img_b.colorspace_settings.name = "Non-Color"
        img_b.pack()
        tex_bmp.image = img_b

        tex_rgh = nt.nodes.new("ShaderNodeTexImage")
        img_r = bpy.data.images.load(str(p_rgh), check_existing=True)
        img_r.colorspace_settings.name = "Non-Color"
        img_r.pack()
        tex_rgh.image = img_r

        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 6
        ao.inputs["Distance"].default_value = 0.012
        ao_ramp = nt.nodes.new("ShaderNodeMapRange")
        ao_ramp.inputs["From Min"].default_value = 0.18
        ao_ramp.inputs["From Max"].default_value = 1.0
        ao_ramp.inputs["To Min"].default_value = 0.36
        ao_ramp.inputs["To Max"].default_value = 1.0

        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.inputs["Factor"].default_value = 0.92

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.95
        bump.inputs["Distance"].default_value = 0.0036

        nt.links.new(tex_coord.outputs["UV"], tex_alb.inputs["Vector"])
        nt.links.new(tex_coord.outputs["UV"], tex_bmp.inputs["Vector"])
        nt.links.new(tex_coord.outputs["UV"], tex_rgh.inputs["Vector"])
        nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Value"])
        nt.links.new(tex_alb.outputs["Color"], mix_ao.inputs["A"])
        nt.links.new(ao_ramp.outputs["Result"], mix_ao.inputs["B"])
        nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
        nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])
        nt.links.new(tex_bmp.outputs["Color"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.76, 0.53, 0.44, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.40

    _wrap_with_horizontal_wrist_fade(nt, bsdf.outputs["BSDF"], out)
    return mat


def create_fingernail_material(name: str = "RealFingernail") -> bpy.types.Material:
    """Natural translucent keratin fingernail material with horizontal wrist fade."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.62, 0.46, 0.41, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.48
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.16
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.0
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.12
        bsdf.inputs["Subsurface Scale"].default_value = 0.003
    _wrap_with_horizontal_wrist_fade(nt, bsdf.outputs["BSDF"], out)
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
    _wrap_with_horizontal_wrist_fade(nt, bsdf.outputs["BSDF"], out)
    return mat


def create_white_sleeve_material(name: str = "WhiteShirtSleeve") -> bpy.types.Material:
    """Crisp tailored white twill shirt cuff with AO hem depth and linear horizontal wrist fade into black."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    tex_dir = Path(__file__).resolve().parent.parent / "assets" / "textures"
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.28
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.08

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (22.0, 22.0, 22.0)
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    tex_alb = _add_pbr_tex(nt, tex_dir / "cotton_albedo.png", mapping, "sRGB")
    tex_rgh = _add_pbr_tex(nt, tex_dir / "cotton_roughness.png", mapping, "Non-Color")
    tex_bmp = _add_pbr_tex(nt, tex_dir / "cotton_bump.png", mapping, "Non-Color")

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 6
    ao.inputs["Distance"].default_value = 0.025
    ao_ramp = nt.nodes.new("ShaderNodeMapRange")
    ao_ramp.inputs["From Min"].default_value = 0.15
    ao_ramp.inputs["From Max"].default_value = 1.0
    ao_ramp.inputs["To Min"].default_value = 0.48
    ao_ramp.inputs["To Max"].default_value = 1.0

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.90

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.26
    bump.inputs["Distance"].default_value = 0.0010

    nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Value"])
    nt.links.new(tex_alb.outputs["Color"], mix_ao.inputs["A"])
    nt.links.new(ao_ramp.outputs["Result"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(tex_bmp.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    _wrap_with_horizontal_wrist_fade(nt, bsdf.outputs["BSDF"], out)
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
    """Create structured white shirt barrel cuffs right behind the wrist with subtle stitched rim & folds."""
    bpy.context.view_layer.update()
    pb = rig.pose.bones
    wr_y = 0.5 * ((rig.matrix_world @ pb["wrist.L"].head).y + (rig.matrix_world @ pb["wrist.R"].head).y)
    cuff_end_y = wr_y - 0.011
    cuff_start_y = cuff_end_y - 0.070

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
        dy_cuff = cuff_end_y - wpos.y
        if wpos.y >= cuff_start_y:
            # Snug tailored shirt cuff collar + stitched rim 4 mm from edge + oblique drape folds
            seam = -0.0007 * math.exp(-((dy_cuff - 0.004) / 0.0016) ** 2)
            fold = 0.0008 * math.sin(dy_cuff * 55.0 + v.co.x * 52.0) * min(1.0, dy_cuff / 0.022)
            expand = 0.0022 + seam + fold
        else:
            fold = 0.0009 * math.sin(wpos.y * 85.0 + v.co.x * 55.0)
            expand = 0.0025 + fold
        v.co = mw_inv @ (wpos + wnorm * expand)

    bm_s.to_mesh(sleeve_obj.data)
    bm_s.free()
    sleeve_obj.data.update()

    mw_glove = basemesh.matrix_world.copy()
    bm_g = bmesh.new()
    bm_g.from_mesh(basemesh.data)
    bm_g.verts.ensure_lookup_table()
    to_del_g = [v for v in bm_g.verts if (mw_glove @ v.co).y < (cuff_end_y - 0.032)]
    bmesh.ops.delete(bm_g, geom=to_del_g, context="VERTS")
    bm_g.to_mesh(basemesh.data)
    bm_g.free()
    basemesh.data.update()

    arm_mod = sleeve_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = rig
    arm_mod.use_deform_preserve_volume = True
    corr = sleeve_obj.modifiers.new("CorrectiveSmooth", "CORRECTIVE_SMOOTH")
    corr.factor = 0.65
    corr.iterations = 6
    corr.smooth_type = "LENGTH_WEIGHTED"
    sol = sleeve_obj.modifiers.new("CuffThickness", "SOLIDIFY")
    sol.thickness = 0.0024
    sol.offset = 1.0
    sub = sleeve_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 2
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

    sleeve_mat = create_white_sleeve_material("WhiteShirtSleeve")
    basemesh.data.materials.clear()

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
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=0.55, repeat=4, expand=0.1)
    bpy.ops.object.mode_set(mode="OBJECT")

    if style == "bare":
        tex_dir = Path(__file__).resolve().parent.parent / "assets" / "textures"
        skin_maps = bake_anatomical_hand_maps(basemesh, rig, tex_dir, size=1536)
        basemesh.data.materials.append(create_bare_skin_material("RealHumanSkin", skin_maps=skin_maps))
        assign_fingernail_faces(basemesh, rig, create_fingernail_material("RealFingernail"))
    else:
        basemesh.data.materials.append(create_black_glove_material("BlackPianistGlove"))
        disp = basemesh.modifiers.new(name="GloveThickness", type="DISPLACE")
        disp.strength = 0.00045
        bpy.context.view_layer.objects.active = basemesh
        bpy.ops.object.modifier_apply(modifier=disp.name)

    if with_sleeves:
        build_tailored_sleeves_from_arms(basemesh, rig, sleeve_mat)

    arm_mod = basemesh.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = rig
    arm_mod.use_deform_preserve_volume = True
    corr = basemesh.modifiers.new(name="CorrectiveSmooth", type="CORRECTIVE_SMOOTH")
    corr.factor = 0.80
    corr.iterations = 10
    corr.smooth_type = "LENGTH_WEIGHTED"
    sub = basemesh.modifiers.new(name="Subsurf", type="SUBSURF")
    sub.levels = 1
    sub.render_levels = 2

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
