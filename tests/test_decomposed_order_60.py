#!/usr/bin/env python3
"""Regression test for issue #60: decomposed transform order (T·Rz·Ry·Rx·S).

Verifies that:
  1. Static object with location + rotation + scale exports in COLLADA
     translate -> rotateZ -> rotateY -> rotateX -> scale order and round-trips
     to the exact matrix_world.
  2. Multi-level parent/child hierarchy with decomposed transforms round-trips
     accurately.
  3. Moved + rotated + scaled armature exported with keys-mode animation
     round-trips rest and animated transforms accurately across frames.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = os.path.join(REPO_ROOT, ".tools")


def find_blender5() -> str:
    env = os.environ.get("BLENDER_5X")
    if env and os.path.exists(env):
        return env
    for pat in (
        os.path.join(TOOLS_DIR, "blender-5.*", "blender.exe"),
        os.path.join(TOOLS_DIR, "blender-5.*", "blender"),
    ):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    which = shutil.which("blender")
    if which:
        return which
    raise RuntimeError("Blender 5.x executable not found; set BLENDER_5X")


WORKER = r"""
import math
import os
import re
import sys
import bpy

repo_root, tmpdir = sys.argv[-2], sys.argv[-1]
sys.path.insert(0, repo_root)
import io_scene_collada
io_scene_collada.register()


def clear_scene():
    bpy.ops.wm.read_homefile(use_empty=True)


def max_mat_diff(a, b):
    return max(abs(a[i][j] - b[i][j]) for i in range(4) for j in range(4))


# --- 1. Exact repro from issue #60 ---
clear_scene()
bpy.ops.mesh.primitive_cube_add(location=(1.0, 2.0, 3.0), rotation=(0.5, 0.0, 0.0))
ob = bpy.context.object
ob.name = "MovedCube"
ob.scale = (2.0, 1.0, 1.0)
bpy.context.view_layer.update()
want_mat = ob.matrix_world.copy()

out1 = os.path.join(tmpdir, "decomposed_single.dae")
res = bpy.ops.wm.collada_export(
    filepath=out1,
    include_animations=False,
    export_object_transformation_type_selection="decomposed",
)
assert "FINISHED" in res, f"Export failed: {res}"
xml1 = open(out1, encoding="utf-8").read()
order1 = re.findall(r'<(scale|rotate|translate) sid="([^"]+)"', xml1)
expected_order = [
    ("translate", "location"),
    ("rotate", "rotationZ"),
    ("rotate", "rotationY"),
    ("rotate", "rotationX"),
    ("scale", "scale"),
]
assert order1 == expected_order, f"Wrong decomposed order: {order1}"

clear_scene()
res = bpy.ops.wm.collada_import(filepath=out1)
assert "FINISHED" in res, f"Import failed: {res}"
got = [o for o in bpy.data.objects if o.type == "MESH"][0]
bpy.context.view_layer.update()
diff1 = max_mat_diff(want_mat, got.matrix_world)
assert diff1 < 1e-4, f"Single object round-trip diff {diff1}: got loc {tuple(got.matrix_world.translation)}"
print(f"PASS 1: single decomposed object (max_diff={diff1:.2e})")


# --- 2. Multi-level hierarchy ---
clear_scene()
root = bpy.data.objects.new("RootEmpty", None)
root.location = (1.5, -2.0, 0.5)
root.rotation_euler = (math.radians(15), math.radians(30), math.radians(45))
root.scale = (1.2, 1.0, 0.8)
bpy.context.scene.collection.objects.link(root)

bpy.ops.mesh.primitive_cube_add(location=(0, 0, 0))
child = bpy.context.active_object
child.name = "ChildCube"
child.parent = root
child.location = (2.0, -0.5, 1.0)
child.rotation_euler = (math.radians(25), math.radians(60), math.radians(-10))
child.scale = (0.5, 1.5, 2.0)
bpy.context.view_layer.update()

want_mats = {o.name: o.matrix_world.copy() for o in (root, child)}
out2 = os.path.join(tmpdir, "decomposed_hierarchy.dae")
res = bpy.ops.wm.collada_export(
    filepath=out2,
    include_animations=False,
    export_object_transformation_type_selection="decomposed",
)
assert "FINISHED" in res

clear_scene()
res = bpy.ops.wm.collada_import(filepath=out2)
assert "FINISHED" in res
bpy.context.view_layer.update()
for name, want in want_mats.items():
    got_ob = bpy.data.objects[name]
    d = max_mat_diff(want, got_ob.matrix_world)
    assert d < 1e-4, f"Hierarchy {name} diff={d}"
print("PASS 2: hierarchy decomposed round-trip")


# --- 3. Moved + rotated + scaled armature with keys-mode animation ---
clear_scene()
arm_d = bpy.data.armatures.new("Arm")
arm = bpy.data.objects.new("Arm", arm_d)
arm.location = (1.0, 2.0, 3.0)
arm.rotation_euler = (math.radians(20), math.radians(-35), math.radians(50))
arm.scale = (1.5, 1.0, 0.75)
bpy.context.scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
b1 = arm_d.edit_bones.new("Root")
b1.head = (0, 0, 0)
b1.tail = (0, 0, 1)
b2 = arm_d.edit_bones.new("Tip")
b2.parent = b1
b2.head = (0, 0, 1)
b2.tail = (0, 1, 2)
bpy.ops.object.mode_set(mode="OBJECT")

arm.keyframe_insert("location", frame=1)
arm.keyframe_insert("rotation_euler", frame=1)
arm.location = (2.5, 1.0, 4.0)
arm.rotation_euler = (math.radians(40), math.radians(10), math.radians(80))
arm.keyframe_insert("location", frame=10)
arm.keyframe_insert("rotation_euler", frame=10)

pb = arm.pose.bones["Tip"]
pb.rotation_mode = "XYZ"
pb.rotation_euler = (0.0, 0.0, 0.0)
pb.keyframe_insert("rotation_euler", frame=1)
pb.rotation_euler = (math.radians(30), math.radians(-20), math.radians(15))
pb.keyframe_insert("rotation_euler", frame=10)

bpy.context.scene.frame_start = 1
bpy.context.scene.frame_end = 10

want_frames = {}
for fr in (1, 5, 10):
    bpy.context.scene.frame_set(fr)
    bpy.context.view_layer.update()
    want_frames[fr] = (
        arm.matrix_world.copy(),
        (arm.matrix_world @ arm.pose.bones["Tip"].matrix).copy(),
    )

out3 = os.path.join(tmpdir, "keys_armature.dae")
bpy.context.scene.frame_set(1)
res = bpy.ops.wm.collada_export(
    filepath=out3,
    include_animations=True,
    export_animation_type_selection="keys",
    keep_smooth_curves=True,
)
assert "FINISHED" in res

clear_scene()
res = bpy.ops.wm.collada_import(filepath=out3)
assert "FINISHED" in res
got_arm = bpy.data.objects["Arm"]
for fr, (want_arm_m, want_tip_m) in want_frames.items():
    bpy.context.scene.frame_set(fr)
    bpy.context.view_layer.update()
    da = max_mat_diff(want_arm_m, got_arm.matrix_world)
    dt = max_mat_diff(want_tip_m, got_arm.matrix_world @ got_arm.pose.bones["Tip"].matrix)
    assert da < 1e-3, f"Frame {fr} armature diff={da}"
    if fr in (1, 10):
        assert dt < 1e-3, f"Frame {fr} Tip bone world diff={dt}"
print("PASS 3: keys-mode animated moved+rotated armature round-trip")
"""


def main() -> int:
    blender = find_blender5()
    with tempfile.TemporaryDirectory(prefix="dae_decomposed60_") as tmpdir:
        script = os.path.join(tmpdir, "worker.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(WORKER)
        res = subprocess.run(
            [blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", script, "--", REPO_ROOT, tmpdir],
            capture_output=True,
            text=True,
        )
        print(res.stdout)
        if res.returncode != 0:
            print(res.stderr)
            return res.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
