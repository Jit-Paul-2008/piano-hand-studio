"""Export the hand rig's rest-pose bone chains to JSON so studio/handmodel.py can run the same FK outside Blender.

Usage: blender -b assets/piano_hands.blend --python blender/export_rig.py -- assets/hand_rig.json
"""
import json
import sys

import bpy

out = sys.argv[sys.argv.index("--") + 1]
rig = bpy.data.objects["Human.rig"]


def mat(m):
    return [list(map(float, row)) for row in m]


data = {"rig_world": mat(rig.matrix_world), "sides": {}}
for side in ("L", "R"):
    bones = {}
    names = [f"wrist.{side}"] + [f"metacarpal{i}.{side}" for i in range(1, 5)]
    names += [f"finger{f}-{s}.{side}" for f in range(1, 6) for s in range(1, 4)]
    for n in names:
        b = rig.data.bones[n]
        bones[n] = {"parent": b.parent.name, "matrix_local": mat(b.matrix_local), "length": float(b.length)}
    chains = {}
    for f in range(1, 6):
        chain = [f"finger{f}-{s}.{side}" for s in range(1, 4)]
        p = rig.data.bones[chain[0]].parent
        pre = []
        while p is not None and not p.name.startswith("wrist"):
            pre.insert(0, p.name)
            p = p.parent
        chains[str(f)] = pre + chain
    data["sides"][side] = {"bones": bones, "chains": chains}
with open(out, "w") as fh:
    json.dump(data, fh)
print("exported rig ->", out)
