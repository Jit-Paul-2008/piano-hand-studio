"""Build the falling-notes piano scene from a performance plan, then render a frame range.

blender -b assets/piano_hands.blend --python blender/render_scene.py -- \
    --plan build/plan.json --out build/frames --res 1920x1080 --samples 64 --frames 1-300 [--save scene.blend]

Look: top-down camera, keys floating in a black void, pressed keys glowing white-violet, purple glowing note
blocks falling onto the back edge of the keys, a white-hot flare where a note meets its key, bloom.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from studio.keyboard import (BLACK_KEY_HEIGHT, BLACK_KEY_LEN, BLACK_KEY_WIDTH, KEY_TRAVEL, KEYS,  # noqa: E402
                             WHITE_KEY_LEN, WHITE_KEY_WIDTH)

KEY_PIVOT_Y = 0.40          # keys hinge well behind the visible part, like a real action
NOTE_SPEED = 0.15           # m/s the note blocks fall
NOTE_Z = 0.016
CAM_Y, CAM_Z, LENS = 0.121, 3.0, 86.0


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True)
    p.add_argument("--look", default="{}", help="JSON overrides for colours and strengths")
    p.add_argument("--out", default="")
    p.add_argument("--res", default="1280x720")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--frames", default="")
    p.add_argument("--save", default="")
    p.add_argument("--motion-blur", type=int, default=1)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    return a


LOOK = {
    "note_color": [0.30, 0.06, 1.0],
    "note_color_hot": [0.62, 0.38, 1.0],
    "note_strength": 2.2,
    "key_glow_color": [0.78, 0.70, 1.0],
    "key_glow_strength": 4.0,
    "flare_strength": 40.0,
    "key_light_w": 9.0,
    "rim_light_w": 6.0,
    "bloom_threshold": 0.8,
    "bloom_strength": 0.6,
}


# ---------------------------------------------------------------- helpers
def set_fcurve(id_owner, data_path, index, frames, values, interp="LINEAR"):
    """Write many keyframes at once (keyframe_insert per frame is far too slow for minutes of animation)."""
    ad = id_owner.animation_data or id_owner.animation_data_create()
    if ad.action is None:
        ad.action = bpy.data.actions.new(f"{id_owner.name}_act")
    # keyframe_insert creates the fcurve inside the right action slot; then bulk-fill it
    id_owner.keyframe_insert(data_path, index=-1 if data_path.startswith('["') else index, frame=frames[0])
    fc = ad.action.fcurves.find(data_path, index=index)
    fc.keyframe_points.clear()
    n = len(frames)
    fc.keyframe_points.add(n)
    co = [0.0] * (2 * n)
    co[0::2] = frames
    co[1::2] = values
    fc.keyframe_points.foreach_set("co", co)
    code = {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2}[interp]
    fc.keyframe_points.foreach_set("interpolation", [code] * n)
    fc.update()
    return fc


def emission_mat(name, color, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs[0], out.inputs[0])
    return m


def key_material(name, base, rough, glow_color, glow_strength):
    """Principled key surface + emission driven by the object's animated 'glow' property."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*base, 1)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Coat Weight"].default_value = 0.6
    bsdf.inputs["Coat Roughness"].default_value = 0.08
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "OBJECT"
    attr.attribute_name = "glow"
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = glow_strength
    nt.links.new(attr.outputs["Fac"], mul.inputs[0])
    bsdf.inputs["Emission Color"].default_value = (*glow_color, 1)
    nt.links.new(mul.outputs[0], bsdf.inputs["Emission Strength"])
    return m


def flare_material(strength):
    """Hot spot at the back of a key, visible only while the key is held (object 'glow')."""
    m = bpy.data.materials.new("Flare")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.92, 0.86, 1.0, 1)
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "OBJECT"
    attr.attribute_name = "glow"
    em.inputs["Strength"].default_value = strength
    # radial falloff across the little quad (UV centre is brightest)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    grad = nt.nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = "SPHERICAL"
    mapn = nt.nodes.new("ShaderNodeMapping")
    mapn.inputs["Location"].default_value = (-1.0, -1.0, 0)
    mapn.inputs["Scale"].default_value = (2.0, 2.0, 1)
    nt.links.new(tc.outputs["UV"], mapn.inputs[0])
    nt.links.new(mapn.outputs[0], grad.inputs[0])
    fac = nt.nodes.new("ShaderNodeMath")
    fac.operation = "MULTIPLY"
    nt.links.new(grad.outputs["Fac"], fac.inputs[0])
    nt.links.new(attr.outputs["Fac"], fac.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(fac.outputs[0], mix.inputs[0])
    nt.links.new(mix.outputs[0], out.inputs[0])
    m.blend_method = "BLEND" if hasattr(m, "blend_method") else None
    return m


def note_material(look):
    """Purple glowing blocks with a soft cloudy texture; invisible below the key back edge (y < 0.15)."""
    m = bpy.data.materials.new("NoteGlow")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    L = nt.links.new
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    L(geo.outputs["Position"], sep.inputs[0])
    clip = nt.nodes.new("ShaderNodeMath")
    clip.operation = "GREATER_THAN"
    clip.inputs[1].default_value = WHITE_KEY_LEN
    L(sep.outputs["Y"], clip.inputs[0])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 60.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.6
    tc = nt.nodes.new("ShaderNodeTexCoord")
    L(tc.outputs["Object"], noise.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (*look["note_color"], 1)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (*look["note_color_hot"], 1)
    L(noise.outputs["Fac"], ramp.inputs[0])
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = look["note_strength"]
    L(ramp.outputs[0], em.inputs["Color"])
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    L(clip.outputs[0], mix.inputs[0])
    L(tr.outputs[0], mix.inputs[1])
    L(em.outputs[0], mix.inputs[2])
    L(mix.outputs[0], out.inputs[0])
    return m


# ---------------------------------------------------------------- scene parts
def build_keys(plan, fps, look):
    white = key_material("KeyWhite", (0.55, 0.55, 0.57), 0.3, look["key_glow_color"], look["key_glow_strength"])
    black = key_material("KeyBlack", (0.012, 0.012, 0.014), 0.18, look["key_glow_color"], look["key_glow_strength"] * 0.8)
    flare = flare_material(look["flare_strength"])
    col = bpy.data.collections.new("Keys")
    bpy.context.scene.collection.children.link(col)
    kf = plan["keys"]
    theta = KEY_TRAVEL / KEY_PIVOT_Y
    for p, k in KEYS.items():
        me = bpy.data.meshes.new(f"key{p}")
        bm = bmesh.new()
        if k.is_black:
            w, y0, y1, z0, z1 = BLACK_KEY_WIDTH, WHITE_KEY_LEN - BLACK_KEY_LEN, WHITE_KEY_LEN, -0.004, BLACK_KEY_HEIGHT
        else:
            w, y0, y1, z0, z1 = WHITE_KEY_WIDTH, 0.0, WHITE_KEY_LEN, -0.022, 0.0
        r = bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(w, y1 - y0, z1 - z0), verts=r["verts"])
        bmesh.ops.translate(bm, vec=(0, (y0 + y1) / 2 - KEY_PIVOT_Y, (z0 + z1) / 2), verts=r["verts"])
        if k.is_black:  # narrower top, like real black keys
            for v in r["verts"]:
                if v.co.z > 0:
                    v.co.x *= 0.82
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.0009, segments=1, affect="EDGES")
        nfaces = len(bm.faces)
        # flare quad hovering just above the back of the key (second material slot)
        fz = z1 + 0.002
        fw = w * 1.6
        vs = [bm.verts.new((sx * fw / 2, WHITE_KEY_LEN - 0.004 + sy * 0.014 - KEY_PIVOT_Y, fz)) for sx, sy in
              ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        f = bm.faces.new(vs)
        uv = bm.loops.layers.uv.verify()
        for loop, (u, v) in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
            loop[uv].uv = (u, v)
        f.material_index = 1
        bm.to_mesh(me)
        bm.free()
        for poly in me.polygons[:nfaces]:
            poly.use_smooth = False
        me.materials.append(black if k.is_black else white)
        me.materials.append(flare)
        ob = bpy.data.objects.new(f"Key{p}", me)
        ob.location = (k.x, KEY_PIVOT_Y, 0.0)
        ob["glow"] = 0.0
        col.objects.link(ob)
        frames = kf.get(str(p))
        if frames:
            fr = [1 + t * fps for t, _ in frames]
            set_fcurve(ob, "rotation_euler", 0, fr, [theta * d for _, d in frames])
            set_fcurve(ob, '["glow"]', 0, fr, [d for _, d in frames])
    return col


def build_notes(plan, look):
    me = bpy.data.meshes.new("Notes")
    bm = bmesh.new()
    for n in plan["notes"]:
        k = KEYS[n["pitch"]]
        w = 0.0118 if k.is_black else 0.0186
        y0 = WHITE_KEY_LEN + NOTE_SPEED * n["start"]
        y1 = WHITE_KEY_LEN + NOTE_SPEED * max(n["end"], n["start"] + 0.08)
        r = bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(w, y1 - y0, 0.003), verts=r["verts"])
        bmesh.ops.translate(bm, vec=(k.x, (y0 + y1) / 2, NOTE_Z + (0.002 if k.is_black else 0)), verts=r["verts"])
    bm.to_mesh(me)
    bm.free()
    me.materials.append(note_material(look))
    ob = bpy.data.objects.new("Notes", me)
    bpy.context.scene.collection.objects.link(ob)
    bev = ob.modifiers.new("Round", "BEVEL")
    bev.width = 0.0028
    bev.segments = 4
    bev.limit_method = "ANGLE"
    fps = plan["fps"]
    end = plan["n_frames"]
    set_fcurve(ob, "location", 1, [1, 1 + end], [0.0, -NOTE_SPEED * end / fps])
    return ob


def setup_hands(plan, fps):
    rig = bpy.data.objects["Human.rig"]
    body = bpy.data.objects["Human"]
    for name in ("WhiteSleeves",):
        o = bpy.data.objects.get(name)
        if o:
            bpy.data.objects.remove(o)
    # elbow region: anything weighted to the upper arm follows the forearm root instead
    for side in "LR":
        src = [body.vertex_groups.get(f"upperarm0{i}.{side}") for i in (1, 2)]
        dst = body.vertex_groups.get(f"lowerarm01.{side}")
        for v in body.data.vertices:
            add = 0.0
            for g in v.groups:
                if any(s is not None and g.group == s.index for s in src):
                    add += g.weight
                    g.weight = 0.0
            if add > 0 and dst is not None:
                dst.add([v.index], add, "ADD")
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for side in "LR":
        rig.data.edit_bones[f"lowerarm01.{side}"].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in rig.pose.bones:
        for c in list(pb.constraints):
            pb.constraints.remove(c)
        pb.rotation_mode = "QUATERNION"
    rig_names = json.loads((ROOT / "assets" / "hand_rig.json").read_text())["sides"]
    for side in "LR":
        h = plan["hands"][side]
        n = len(h["wrist_loc"])
        fr = [1.0 + i for i in range(n)]
        wt = bpy.data.objects.new(f"WristTarget.{side}", None)
        el = bpy.data.objects.new(f"ElbowTarget.{side}", None)
        for o in (wt, el):
            bpy.context.scene.collection.objects.link(o)
            o.parent = rig
            o.empty_display_size = 0.02
        wt.rotation_mode = "QUATERNION"
        for i in range(3):
            set_fcurve(wt, "location", i, fr, [p[i] for p in h["wrist_loc"]])
            set_fcurve(el, "location", i, fr, [p[i] for p in h["elbow"]])
        for i in range(4):
            set_fcurve(wt, "rotation_quaternion", i, fr, [q[i] for q in h["wrist_quat"]])
        pb = rig.pose.bones
        c = pb[f"lowerarm01.{side}"].constraints.new("COPY_LOCATION")
        c.target = el
        for bn in (f"lowerarm01.{side}", f"lowerarm02.{side}"):
            c = pb[bn].constraints.new("DAMPED_TRACK")
            c.target = wt
        c = pb[f"wrist.{side}"].constraints.new("COPY_LOCATION")
        c.target = wt
        c = pb[f"wrist.{side}"].constraints.new("COPY_ROTATION")
        c.target = wt
        # fingers: plan angles (spread, flex1, flex2) -> basis rotations of the three segments
        chains = rig_names[side]["chains"]
        for f in range(1, 6):
            names = chains[str(f)][-3:]
            ang = h["fingers"][str(f)]
            qs = [[], [], []]
            for s, f1, f2 in ang:
                q1 = Quaternion((0, 0, 1), s) @ Quaternion((1, 0, 0), f1)
                qs[0].append(q1)
                qs[1].append(Quaternion((1, 0, 0), f2))
                qs[2].append(Quaternion((1, 0, 0), 0.7 * f2))
            for seg in range(3):
                path = f'pose.bones["{names[seg]}"].rotation_quaternion'
                for i in range(4):
                    set_fcurve(rig, path, i, fr, [q[i] for q in qs[seg]])
    # skin fades to black toward the elbow, so the cut end of the arm mesh never shows
    ys = [v.co.y for v in body.data.vertices]
    y_min, y_max = min(ys), max(ys)
    for mat in body.data.materials:
        if mat is None or not mat.use_nodes:
            continue
        nt = mat.node_tree
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
        link = out.inputs["Surface"].links[0]
        src = link.from_socket
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Generated"], sep.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = (-0.255 - y_min) / (y_max - y_min)
        mr.inputs["From Max"].default_value = (-0.175 - y_min) / (y_max - y_min)
        mr.interpolation_type = "SMOOTHSTEP"
        nt.links.new(sep.outputs["Y"], mr.inputs["Value"])
        dark = nt.nodes.new("ShaderNodeEmission")
        dark.inputs["Strength"].default_value = 0.0
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(mr.outputs[0], mix.inputs[0])
        nt.links.new(dark.outputs[0], mix.inputs[1])
        nt.links.new(src, mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return rig


def setup_world_camera_lights(look, res, samples, motion_blur):
    sc = bpy.context.scene
    world = sc.world or bpy.data.worlds.new("World")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = LENS
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.5
    cam = bpy.data.objects.new("Camera", cam_data)
    cam.location = (0.0, CAM_Y, CAM_Z)
    sc.collection.objects.link(cam)
    sc.camera = cam

    def area(name, loc, target, size, power, color):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size = size
        ld.energy = power
        ld.color = color
        ob = bpy.data.objects.new(name, ld)
        ob.location = loc
        d = Vector(target) - Vector(loc)
        ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(ob)
        return ob

    area("KeyLight", (0.0, -0.75, 1.1), (0.0, 0.0, 0.0), 1.2, look["key_light_w"], (1.0, 0.93, 0.86))
    area("RimLight", (0.0, 0.9, 0.35), (0.0, -0.05, 0.05), 1.4, look["rim_light_w"], (0.62, 0.45, 1.0))
    w, h = (int(v) for v in res.split("x"))
    r = sc.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y = w, h
    r.resolution_percentage = 100
    r.fps = 30
    r.use_motion_blur = bool(motion_blur)
    r.motion_blur_shutter = 0.5
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.use_persistent_data = True
    cy = sc.cycles
    cy.device = "CPU"
    cy.samples = samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.use_denoising = True
    try:
        cy.denoiser = "OPENIMAGEDENOISE"
        cy.denoising_prefilter = "FAST"   # ACCURATE triples denoise time for little gain at our sample counts
        cy.denoising_quality = "HIGH"
    except (TypeError, AttributeError):
        pass
    cy.max_bounces = 4
    cy.diffuse_bounces = 2
    cy.glossy_bounces = 2
    cy.transmission_bounces = 2
    cy.transparent_max_bounces = 6
    cy.caustics_reflective = cy.caustics_refractive = False
    cy.blur_glossy = 1.0
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    # bloom
    sc.use_nodes = True
    nt = sc.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    glare = nt.nodes.new("CompositorNodeGlare")
    try:
        glare.glare_type = "BLOOM"
    except TypeError:
        glare.glare_type = "FOG_GLOW"
    for attr, val in (("threshold", look["bloom_threshold"]), ("mix", look["bloom_strength"] - 1.0), ("size", 8),
                      ("quality", "HIGH")):
        if hasattr(glare, attr):
            try:
                setattr(glare, attr, val)
            except (TypeError, ValueError):
                pass
    for name, val in (("Threshold", look["bloom_threshold"]), ("Strength", look["bloom_strength"]), ("Size", 0.7)):
        if name in glare.inputs:
            glare.inputs[name].default_value = val
    nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
    nt.links.new(glare.outputs["Image"], comp.inputs["Image"])


def no_light_sampling():
    """Glowing keys/notes/flares are seen directly and via bounces, but not sampled as lights: with thousands of
    emissive triangles in the light tree every sample gets several times slower."""
    for m in bpy.data.materials:
        if m.name.startswith(("Key", "Flare", "NoteGlow")):
            m.cycles.emission_sampling = "NONE"


def main():
    a = args()
    LOOK.update(json.loads(a.look))
    plan = json.loads(Path(a.plan).read_text())
    fps = plan["fps"]
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, plan["n_frames"]
    setup_world_camera_lights(LOOK, a.res, a.samples, a.motion_blur)
    build_keys(plan, fps, LOOK)
    build_notes(plan, LOOK)
    setup_hands(plan, fps)
    no_light_sampling()
    if a.save:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.save).resolve()))
    if a.out:
        if a.frames:
            s, e = (int(v) for v in a.frames.split("-"))
            sc.frame_start, sc.frame_end = s, min(e, plan["n_frames"])
        sc.render.filepath = str(Path(a.out).resolve()) + "/f_"
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
