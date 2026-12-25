"""Synthetic CI regression tests for v1.8.0 BeamNG prop rest-pose placement and optional light props.

Zero game files required; runs headless in Blender 5.x.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_blender5() -> str:
    env_b = os.environ.get("BLENDER_5X")
    if env_b and os.path.exists(env_b):
        return env_b
    for cand in (
        r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
        os.path.join(REPO_ROOT, ".tools", "blender-5.3.0-windows-x64", "blender.exe"),
        os.path.join(REPO_ROOT, ".tools", "blender-5.0.1-linux-x64", "blender"),
        os.path.join(REPO_ROOT, ".tools", "blender-5.3.0-linux-x64", "blender"),
    ):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError("Could not locate Blender 5.x binary (set BLENDER_5X)")


WORKER = r'''
import json
import math
import os
import sys
import zipfile

import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
repo_root, tmpdir = argv[0], argv[1]
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import io_scene_collada
from io_scene_collada.beamng import picker
from io_scene_collada.beamng.picker import execute_beamng_import
from io_scene_collada.beamng.resolve import (
    ResolvedNode,
    _mat3_mul,
    _rot3_x,
    _rot3_y,
    _rot3_z,
    compute_prop_placement_pure,
)

io_scene_collada.register()
assert picker.PLACE_PROPS is True, "Expected PLACE_PROPS to be True in 1.8"


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_dae(objs):
    geoms, nodes = [], []
    for name, tx, ty, tz, mat_name in objs:
        gid = f"{name}-mesh"
        geoms.append(f"""<geometry id="{gid}" name="{name}"><mesh>
          <source id="{gid}-p"><float_array id="{gid}-pa" count="9">0 0 0 0.2 0 0 0 0.2 0</float_array>
            <technique_common><accessor source="#{gid}-pa" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
          </source>
          <vertices id="{gid}-v"><input semantic="POSITION" source="#{gid}-p"/></vertices>
          <triangles material="{mat_name}-material" count="1"><input semantic="VERTEX" source="#{gid}-v" offset="0"/><p>0 1 2</p></triangles>
        </mesh></geometry>""")
        nodes.append(
            f'<node id="{name}" name="{name}">'
            f'<matrix>1 0 0 {tx} 0 1 0 {ty} 0 0 1 {tz} 0 0 0 1</matrix>'
            f'<instance_geometry url="#{gid}"><bind_material><technique_common>'
            f'<instance_material symbol="{mat_name}-material" target="#{mat_name}-material"/>'
            f'</technique_common></bind_material></instance_geometry></node>'
        )
    mats = sorted({o[4] for o in objs})
    effs = "".join(f'<effect id="{m}-effect"><profile_COMMON><technique sid="common"><lambert><diffuse><color>0.5 0.5 0.5 1</color></diffuse></lambert></technique></profile_COMMON></effect>' for m in mats)
    mlib = "".join(f'<material id="{m}-material" name="{m}"><instance_effect url="#{m}-effect"/></material>' for m in mats)
    return f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><up_axis>Z_UP</up_axis></asset>
  <library_effects>{effs}</library_effects>
  <library_materials>{mlib}</library_materials>
  <library_geometries>{''.join(geoms)}</library_geometries>
  <library_visual_scenes><visual_scene id="Scene">{''.join(nodes)}</visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>"""


# ---------------------------------------------------------------------------
# 1. Pure math: baseRotationGlobal matches Torque3D Rx(-x) @ Rz(-z) @ Ry(-y)
# ---------------------------------------------------------------------------
nodes_p = {
    "r": ResolvedNode("r", (0.0, 0.0, 0.0), "p", "/"),
    "x": ResolvedNode("x", (2.0, 0.0, 0.0), "p", "/"),
    "y": ResolvedNode("y", (0.0, 3.0, 0.0), "p", "/"),
}
pl_brg = compute_prop_placement_pure(
    {"idRef:": "r", "idX:": "x", "idY:": "y", "baseRotationGlobal": {"x": -47.45, "y": 0.0, "z": 25.15}},
    {}, nodes_p, {}, {},
)
assert pl_brg is not None and pl_brg.has_explicit_rot and not pl_brg.has_explicit_pos
want_brg = _mat3_mul(_mat3_mul(_rot3_x(math.radians(47.45)), _rot3_z(math.radians(-25.15))), _rot3_y(0.0))
for i in range(9):
    assert abs(pl_brg.rot_mat3[i] - want_brg[i // 3][i % 3]) < 1e-6

# baseTranslation uses unit meters (not raw edge lengths 2.0, 3.0)
pl_bt = compute_prop_placement_pure(
    {"idRef:": "r", "idX:": "x", "idY:": "y", "baseTranslation": {"x": 0.5, "y": 0.25, "z": -0.1}},
    {}, nodes_p, {}, {},
)
assert pl_bt is not None and pl_bt.has_explicit_pos
assert abs(pl_bt.pos[0] - 0.5) < 1e-6
assert abs(pl_bt.pos[1] - 0.25) < 1e-6
assert abs(pl_bt.pos[2] - 0.1) < 1e-6  # ny x nx = (0,0,-1)

# Dynamic rest-pose rotation (-X -Z -Y intrinsic) & translation (fraction vs meters)
pl_dyn = compute_prop_placement_pure(
    {
        "idRef:": "r", "idX:": "x", "idY:": "y",
        "baseTranslation": {"x": 0.0, "y": 0.0, "z": 0.0},
        "rotation": {"x": 10.0, "y": 0.0, "z": 0.0},
        "translation": {"x": 0.1, "y": 0.0, "z": 0.0},
        "min": -10, "max": 10, "offset": 2.0,
    },
    {}, nodes_p, {}, {},
)
assert pl_dyn is not None and pl_dyn.dyn_rot_mat3 is not None
assert abs(pl_dyn.pos[0] - 0.4) < 1e-6  # 0.1 * vx(2.0) * offset(2.0)

pl_dyn_m = compute_prop_placement_pure(
    {
        "idRef:": "r", "idX:": "x", "idY:": "y",
        "baseTranslation": {"x": 0.0, "y": 0.0, "z": 0.0},
        "translation": {"x": 0.1, "y": 0.0, "z": 0.0},
        "min": -10, "max": 10, "offset": 2.0,
        "translationUseMeters": True,
    },
    {}, nodes_p, {}, {},
)
assert pl_dyn_m is not None
assert abs(pl_dyn_m.pos[0] - 0.2) < 1e-6  # 0.1 * nx(1.0) * offset(2.0)
print("  PASS prop_pure_math_brg_bt_dyn")


# ---------------------------------------------------------------------------
# 2. Full import: explicit prop, in-place prop + nodeMove, missing-ref fallback,
#    materialOverride, Origin<->In-Game toggle, optional SPOTLIGHT/POINTLIGHT
# ---------------------------------------------------------------------------
reset()
jbeam = json.dumps({
    "pv_main": {
        "slotType": "main",
        "slots": [
            ["type", "default", "description"],
            ["pv_cab", "pv_cab_std", "Cab", {"nodeMove": {"x": 0.0, "y": 1.0, "z": 0.5}}],
        ],
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": "body"},
            ["n0", 0.0, 0.0, 1.0],
            ["n1", 1.0, 0.0, 1.0],
            ["n2", 0.0, 1.0, 1.0],
        ],
        "props": [
            ["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation", "min", "max", "offset", "multiplier"],
            # Explicit baseTranslationGlobal prop
            ["steer", "pv_btg", "n0", "n1", "n2", {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1,
             {"baseTranslationGlobal": {"x": 0.4, "y": -0.5, "z": 1.2}, "baseRotationGlobal": {"x": 0, "y": 0, "z": 0}, "materialOverride": [["mat_a", "mat_b"]]}],
            # Missing ref nodes -> stays in Needs placement
            ["bad", "pv_bad", "no_ref", "no_x", "no_y", {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1],
            # SPOTLIGHT & POINTLIGHT props
            ["lowbeam", "SPOTLIGHT", "n0", "n1", "n2", {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1,
             {"baseTranslationGlobal": {"x": 0.6, "y": -1.5, "z": 0.8}, "baseRotationGlobal": {"x": 0, "y": 0, "z": 0}, "lightColor": {"r": 255, "g": 200, "b": 100, "a": 255}, "lightInnerAngle": 20, "lightOuterAngle": 60, "lightIntensityCd": 10000}],
            ["dome", "POINTLIGHT", "n0", "n1", "n2", {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1,
             {"baseTranslationGlobal": {"x": 0.0, "y": 0.0, "z": 1.4}, "baseRotationGlobal": {"x": 0, "y": 0, "z": 0}, "lightColor": "#80ff40ff", "lightRange": 3.0}],
        ],
    },
    "pv_cab_std": {
        "slotType": "pv_cab",
        "props": [
            ["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation", "min", "max", "offset", "multiplier"],
            # In-place prop under nodeMove (0, 1.0, 0.5)
            ["rpm", "pv_needle", "n0", "n1", "n2", {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1],
        ],
    },
})
dae_txt = make_dae([
    ("pv_btg", 0.0, 0.0, 0.0, "mat_a"),
    ("pv_bad", 0.2, 0.3, 0.4, "mat_a"),
    ("pv_needle", 0.35, -0.7, 1.1, "mat_a"),
])
zpath = os.path.join(tmpdir, "propveh.zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("vehicles/propveh/propveh.dae", dae_txt)
    zf.writestr("vehicles/propveh/propveh.jbeam", jbeam)
    zf.writestr("vehicles/propveh/base.pc", json.dumps({"format": 2, "parts": {}}))

# Default beamng_import_lights=False skips light objects
ok, _s, warns, errs = execute_beamng_import(
    bpy.context, filepath=zpath, beamng_config="base", beamng_parts_mode="CONFIG",
    use_common=False, beamng_materials="PBR", beamng_import_lights=False,
)
assert ok and not errs, (errs, warns)
assert not any(o.type == "LIGHT" for o in bpy.data.objects)

reset()
ok, _s, warns, errs = execute_beamng_import(
    bpy.context, filepath=zpath, beamng_config="base", beamng_parts_mode="CONFIG",
    use_common=False, beamng_materials="PBR", beamng_import_lights=True,
)
assert ok and not errs, (errs, warns)
bpy.context.view_layer.update()

ob_btg = bpy.data.objects["pv_btg"]
ob_bad = bpy.data.objects["pv_bad"]
ob_ndl = bpy.data.objects["pv_needle"]
root = next(c for c in bpy.data.collections if c.get("beamng_vehicle") == "propveh")
np_coll = next((c for c in root.children if c.name == "Needs placement"), None)

assert ob_btg.get("beamng_placed") is True
assert (ob_btg.matrix_world.translation - Vector((0.4, -0.5, 1.2))).length < 1e-4, ob_btg.matrix_world.translation
assert np_coll is None or ob_btg not in list(np_coll.all_objects)
# materialOverride applied on prop
assert ob_btg.material_slots[0].link == "OBJECT"
assert "mat_b" in ob_btg.material_slots[0].material.name
# PBR paint attributes applied on placed prop
assert "beamng_paint1" in ob_btg

# In-place prop preserves baked .dae pos + slot nodeMove (0, 1.0, 0.5)
assert ob_ndl.get("beamng_placed") is True
assert (ob_ndl.matrix_world.translation - Vector((0.35, 0.3, 1.6))).length < 1e-4, ob_ndl.matrix_world.translation

# Missing ref nodes -> stays in Needs placement at .dae position
assert not ob_bad.get("beamng_placed")
assert np_coll is not None and ob_bad in list(np_coll.all_objects)
assert (ob_bad.matrix_world.translation - Vector((0.2, 0.3, 0.4))).length < 1e-4

# Origin <-> In-Game toggle works on placed prop
for o in bpy.data.objects:
    o.select_set(o == ob_btg)
bpy.context.view_layer.objects.active = ob_btg
bpy.ops.wm.collada_beamng_toggle_placement(mode="ORIGIN")
bpy.context.view_layer.update()
assert (ob_btg.matrix_world.translation - Vector((0.0, 0.0, 0.0))).length < 1e-4
bpy.ops.wm.collada_beamng_toggle_placement(mode="INGAME")
bpy.context.view_layer.update()
assert (ob_btg.matrix_world.translation - Vector((0.4, -0.5, 1.2))).length < 1e-4

# Lights collection created with SPOT and POINT lights
lcoll = next((c for c in root.children if c.name == "Lights"), None)
assert lcoll is not None
lights = [o for o in lcoll.objects if o.type == "LIGHT"]
assert len(lights) == 2, lights
spot_ob = next(o for o in lights if o.data.type == "SPOT")
pt_ob = next(o for o in lights if o.data.type == "POINT")
assert abs(spot_ob.data.spot_size - math.radians(60.0)) < 1e-4
assert (spot_ob.matrix_world.translation - Vector((0.6, -1.5, 0.8))).length < 1e-4
# BeamNG +Y light direction aligns with Blender SPOT -Z direction
spot_dir = (spot_ob.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
assert (spot_dir - Vector((0.0, 1.0, 0.0))).length < 1e-4, spot_dir
assert (pt_ob.matrix_world.translation - Vector((0.0, 0.0, 1.4))).length < 1e-4
assert abs(pt_ob.data.color[1] - 1.0) < 1e-2

# 3. wm.collada_beamng_import_part places a prop using vehicle root nodes
main_coll = next(c for c in root.children if c.get("beamng_part_name") == "pv_main")
before_colls = set(bpy.data.collections)
bpy.ops.wm.collada_beamng_import_part(
    filepath=zpath,
    part_name="pv_cab_std",
    slot_path="/pv_cab/",
    parent_collection=main_coll.name,
    config_name="base",
)
bpy.context.view_layer.update()
imp_cab = next(c for c in bpy.data.collections if c not in before_colls and c.get("beamng_part_name") == "pv_cab_std")
new_ndl = [o for o in imp_cab.objects if o.get("beamng_dae_name") == "pv_needle"][0]
assert new_ndl.get("beamng_placed") is True
assert (new_ndl.matrix_world.translation - Vector((0.35, 0.3, 1.6))).length < 1e-4, new_ndl.matrix_world.translation
print("  PASS prop_full_import_lights_toggle_and_import_part")

print("ALL V1.8.0 PROP TESTS PASSED")
'''


def main() -> int:
    blender = find_blender5()
    with tempfile.TemporaryDirectory() as tmpdir:
        worker_path = os.path.join(tmpdir, "worker.py")
        with open(worker_path, "w", encoding="utf-8") as f:
            f.write(WORKER)
        res = subprocess.run(
            [blender, "--background", "--factory-startup", "--python", worker_path, "--", REPO_ROOT, tmpdir],
            capture_output=True,
            text=True,
        )
        print(res.stdout)
        if res.returncode != 0 or "ALL V1.8.0 PROP TESTS PASSED" not in res.stdout:
            print(res.stderr, file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
