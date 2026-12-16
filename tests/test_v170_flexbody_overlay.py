#!/usr/bin/env python3
"""Tests for 1.7 Flexbody Placement + JBeam Node Debug Overlay (CI-safe, synthetic fixtures).

Covers:
  1. Pure-Python JBeam node parsing & transform math (pos/rot/scale, ZXY Euler,
     mirrored X nodeOffset by sign(pos.x), no X mirroring when pos absent,
     ignoreNodeOffset, nodeMove, numbered nodeRotate1/nodeOffset1/nodeMove1).
  2. Blender 5.x headless import:
     - 4x wheels from common.zip -> 4 linked-duplicate objects sharing 1 Mesh datablock,
       placed at exact mirrored world positions and Z=0/180 rotations in part collections.
     - Flexbody without pos under slot nodeOffset -> Y/Z applied, X NOT mirrored.
     - Flexbody with ignoreNodeOffset -> ignores nodeOffset while honoring nodeMove.
     - Multi-axis rot {x: 70, y: 0, z: 90} + scale {x: 0.8, y: 1, z: 1} -> exact vertex alignment.
     - materialOverride on linked-duplicate brake discs -> shared Mesh datablock with
       per-object material slots (disc_brake_FR vs disc_brake_FL), plus .dae export check.
     - Prop with placement modifiers stays in 'Needs placement' (1.8 scope).
     - JBeam node debug overlay serialization, collection retrieval, toggle handler lifecycle,
       and clean unregister.
     - Public API wm.collada_beamng_import_part places repeated flexbodies & materialOverride.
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
import json
import math
import os
import sys
import zipfile
import bpy
from mathutils import Euler, Matrix, Vector

repo_root, tmpdir = sys.argv[-2], sys.argv[-1]
sys.path.insert(0, repo_root)
import io_scene_collada
io_scene_collada.register()

from io_scene_collada import API_VERSION
from io_scene_collada.beamng.overlay import (
    JBEAM_NODE_COUNT_PROP,
    JBEAM_NODES_PROP,
    collect_scene_jbeam_nodes,
    deserialize_jbeam_nodes,
)
from io_scene_collada.beamng.parts import PartIndex
from io_scene_collada.beamng.picker import execute_beamng_import
from io_scene_collada.beamng.resolve import apply_node_transforms_pure, parse_pc, resolve_config

assert API_VERSION >= (1, 7, 0), f"Expected API_VERSION >= (1,7,0), got {API_VERSION}"


def reset():
    bpy.ops.wm.read_homefile(use_empty=True)


def approx_vec(a, b, tol=1e-4):
    return max(abs(float(a[i]) - float(b[i])) for i in range(3)) < tol


# --- 1. Pure-Python node transform math (mirrors BeamNG utils.lua) ---
# 1a. Mirrored nodeOffset by sign(pos.x), and NO X mirroring when pos.x == 0
p_pos, _ = apply_node_transforms_pure(0.478, 0.0, 0.0, node_offsets={0: (0.25, -1.25, 0.288)})
p_neg, _ = apply_node_transforms_pure(-0.478, 0.0, 0.0, node_offsets={0: (0.25, -1.25, 0.288)})
p_zero, _ = apply_node_transforms_pure(0.0, 0.0, 0.0, node_offsets={0: (0.25, -1.25, 0.288)})
assert approx_vec(p_pos, (0.728, -1.25, 0.288)), p_pos
assert approx_vec(p_neg, (-0.728, -1.25, 0.288)), p_neg
assert approx_vec(p_zero, (0.0, -1.25, 0.288)), p_zero  # sign(0)==0 -> X not mirrored!

# 1b. nodeMove does NOT mirror X even when pos.x <= 0
p_mv, _ = apply_node_transforms_pure(-0.5, 0.0, 0.0, node_moves={0: (0.2, 0.3, 0.4)})
assert approx_vec(p_mv, (-0.3, 0.3, 0.4)), p_mv

# 1c. nodeRotate around pivot + flexbody rot composition
p_rot, r_rot = apply_node_transforms_pure(
    1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    node_rotates={1: (0.0, 0.0, 90.0, 0.0, 0.0, 0.0)},
)
assert approx_vec(p_rot, (0.0, 1.0, 0.0)), p_rot
assert approx_vec(r_rot, (0.0, 0.0, 90.0), tol=1e-3), r_rot

# 1d. Verify ZXY Euler matches autobello roof spare wheel (rot={x:70, y:0, z:90})
rot_mat = Euler((math.radians(70.0), 0.0, math.radians(90.0)), "ZXY").to_matrix()
axle_out = rot_mat @ Vector((1.0, 0.0, 0.0))
assert approx_vec(axle_out, (0.0, math.cos(math.radians(70.0)), math.sin(math.radians(70.0)))), axle_out
print("  PASS 1_pure_node_and_flexbody_math")


# --- 2. Build synthetic vehicle.zip + common.zip for full Blender 1.7 test ---
def make_dae(nodes_spec):
    # nodes_spec: list of (node_name, mat_name, verts_flat_9)
    mats_xml = []
    geoms_xml = []
    nodes_xml = []
    seen_mats = set()
    for nm, mat_nm, verts in nodes_spec:
        if mat_nm not in seen_mats:
            seen_mats.add(mat_nm)
            mats_xml.append(
                f'<material id="{mat_nm}" name="{mat_nm}"><instance_effect url="#E_{mat_nm}"/></material>'
            )
        geoms_xml.append(f'''
    <geometry id="G_{nm}" name="G_{nm}"><mesh>
      <source id="G_{nm}-p"><float_array id="G_{nm}-pa" count="9">{verts}</float_array>
        <technique_common><accessor source="#G_{nm}-pa" count="3" stride="3">
          <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
        </accessor></technique_common></source>
      <vertices id="G_{nm}-v"><input semantic="POSITION" source="#G_{nm}-p"/></vertices>
      <triangles material="{mat_nm}" count="1"><input semantic="VERTEX" source="#G_{nm}-v" offset="0"/><p>0 1 2</p></triangles>
    </mesh></geometry>''')
        nodes_xml.append(f'''
    <node id="{nm}" name="{nm}">
      <instance_geometry url="#G_{nm}"><bind_material><technique_common>
        <instance_material symbol="{mat_nm}" target="#{mat_nm}"/>
      </technique_common></bind_material></instance_geometry>
    </node>''')
    effects_xml = "".join(
        f'<effect id="E_{m}"><profile_COMMON><technique sid="common"><lambert>'
        f'<diffuse><color>0.5 0.5 0.5 1</color></diffuse></lambert></technique></profile_COMMON></effect>'
        for m in sorted(seen_mats)
    )
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">'
        '<asset><up_axis>Z_UP</up_axis></asset>'
        f'<library_effects>{effects_xml}</library_effects>'
        f'<library_materials>{"".join(mats_xml)}</library_materials>'
        f'<library_geometries>{"".join(geoms_xml)}</library_geometries>'
        f'<library_visual_scenes><visual_scene id="S">{"".join(nodes_xml)}</visual_scene></library_visual_scenes>'
        '<scene><instance_visual_scene url="#S"/></scene>'
        '</COLLADA>'
    )


veh_dir = os.path.join(tmpdir, "veh17")
os.makedirs(veh_dir, exist_ok=True)

common_zip = os.path.join(veh_dir, "common.zip")
# Wheel mesh has vertex 1 along +X (1,0,0) so we can verify rotation and scale cleanly
common_dae = make_dae([
    ("common_rim_15", "rim_mat", "0 0 0 1 0 0 0 0 1"),
    ("common_disc", "disc_brake", "0 0 0 1 0 0 0 1 0"),
    ("common_steer", "steer_mat", "0 0 0 0.2 0 0 0 0 0.2"),
])
common_mats = json.dumps({
    "disc_brake": {"mapTo": "disc_brake", "version": 1.5, "Stages": [{"baseColorFactor": [0.5, 0.5, 0.5, 1.0]}]},
    "disc_brake_FR": {"mapTo": "disc_brake_FR", "version": 1.5, "Stages": [{"baseColorFactor": [0.9, 0.1, 0.1, 1.0]}]},
    "disc_brake_FL": {"mapTo": "disc_brake_FL", "version": 1.5, "Stages": [{"baseColorFactor": [0.1, 0.2, 0.9, 1.0]}]},
})
common_jbeam = json.dumps({
    "wheel_15_F": {
        "slotType": "wheel_F",
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["common_rim_15", ["wheel_FR"], [], {"pos": {"x": -0.478, "y": 0.0, "z": 0.0}, "rot": {"x": 0, "y": 0, "z": 180}, "scale": {"x": 1, "y": 1, "z": 1}}],
            ["common_rim_15", ["wheel_FL"], [], {"pos": {"x": 0.478, "y": 0.0, "z": 0.0}, "rot": {"x": 0, "y": 0, "z": 0}, "scale": {"x": 1, "y": 1, "z": 1}}],
        ],
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": "wheel_FL"},
            ["wfl1", 0.478, 0.0, 0.0],
            {"group": "wheel_FR"},
            ["wfr1", -0.478, 0.0, 0.0],
        ],
    },
    "wheel_15_R": {
        "slotType": "wheel_R",
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["common_rim_15", ["wheel_RR"], [], {"pos": {"x": -0.478, "y": 0.0, "z": 0.0}, "rot": {"x": 0, "y": 0, "z": 180}, "scale": {"x": 1, "y": 1, "z": 1}}],
            ["common_rim_15", ["wheel_RL"], [], {"pos": {"x": 0.478, "y": 0.0, "z": 0.0}, "rot": {"x": 0, "y": 0, "z": 0}, "scale": {"x": 1, "y": 1, "z": 1}}],
        ],
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": "wheel_RL"},
            ["wrl1", 0.478, 0.0, 0.0],
            {"group": "wheel_RR"},
            ["wrr1", -0.478, 0.0, 0.0],
        ],
    },
    "steer_common": {
        "slotType": "steer_slot",
        "props": [
            ["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation", "min", "max", "offset", "multiplier"],
            ["steering", "common_steer", "n0", "n1", "n2", {"x": 15, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 1}, {"x": 0, "y": 0, "z": 0}, -450, 450, 0, 1],
        ],
    },
})
with zipfile.ZipFile(common_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("vehicles/common/wheels/wheels.dae", common_dae)
    zf.writestr("vehicles/common/wheels/main.materials.json", common_mats)
    zf.writestr("vehicles/common/wheels/wheels.jbeam", common_jbeam)

car_zip = os.path.join(veh_dir, "car17.zip")
car_dae = make_dae([
    ("car_body_mesh", "body_mat", "0 0 0 1 0 0 0 1 0"),
    ("car_spare_mesh", "body_mat", "0 0 0 1 0 0 0 0 1"),
    ("car_nopos_mesh", "body_mat", "0 0 0 1 0 0 0 1 0"),
    ("car_ign_mesh", "body_mat", "0 0 0 1 0 0 0 1 0"),
])
car_jbeam = json.dumps({
    "car17_main": {
        "slotType": "main",
        "slots": [
            ["type", "default", "description"],
            ["wheel_F", "wheel_15_F", "Front Wheels", {"nodeOffset": {"x": 0.25, "y": -1.25, "z": 0.288}}],
            ["wheel_R", "wheel_15_R", "Rear Wheels", {"nodeOffset": {"x": 0.25, "y": 1.25, "z": 0.288}}],
            ["brake_F", "car17_brake_F", "Front Brakes"],
            ["roof_acc", "car17_roof_acc", "Roof", {"nodeOffset": {"x": 0.30, "y": 0.50, "z": 0.20}, "nodeMove": {"x": 0.0, "y": 0.10, "z": 0.0}}],
            ["steer_slot", "steer_common", "Steering Wheel"],
        ],
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": ["body", "roof", "hub_FR", "hub_FL"]},
            ["n0", 0.0, 0.0, 0.0],
            ["n1", 1.0, 0.0, 0.0],
            ["n2", 0.0, 1.0, 0.0],
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["car_body_mesh", ["body"], []],
            ["car_spare_mesh", ["body"], [], {"pos": {"x": 0.0, "y": 0.904, "z": 1.475}, "rot": {"x": 70, "y": 0, "z": 90}, "scale": {"x": 0.8, "y": 1.0, "z": 1.0}}],
        ],
    },
    "car17_brake_F": {
        "slotType": "brake_F",
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["common_disc", ["hub_FR"], [], {"pos": {"x": -0.72, "y": -1.25, "z": 0.288}, "rot": {"x": 0, "y": 0, "z": 0}, "scale": {"x": 0.8, "y": 0.86, "z": 0.86}, "materialOverride": [["disc_brake", "disc_brake_FR"]]}],
            ["common_disc", ["hub_FL"], [], {"pos": {"x": 0.72, "y": -1.25, "z": 0.288}, "rot": {"x": 180, "y": 0, "z": 0}, "scale": {"x": 0.8, "y": 0.86, "z": 0.86}, "materialOverride": [["disc_brake", "disc_brake_FL"]]}],
        ],
    },
    "car17_roof_acc": {
        "slotType": "roof_acc",
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            # No pos -> nodeOffset.x (0.30) must NOT apply; nodeOffset.y (0.50)+nodeMove.y (0.10)=0.60, z=0.20
            ["car_nopos_mesh", ["roof"], []],
            # ignoreNodeOffset -> ignores nodeOffset completely, still receives nodeMove (0, 0.10, 0)
            ["car_ign_mesh", ["roof"], [], {"ignoreNodeOffset": True}],
        ],
    },
})
with zipfile.ZipFile(car_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("vehicles/car17/car17.dae", car_dae)
    zf.writestr("vehicles/car17/car17.jbeam", car_jbeam)
    zf.writestr("vehicles/car17/base.pc", '{"format": 2, "parts": {}}')


# --- 3. Import full config in Blender 5.x and verify placement, linked duplicates, materialOverride, overlay ---
reset()
ok, summary, warns, errs = execute_beamng_import(
    bpy.context,
    filepath=car_zip,
    cdae_mode=False,
    beamng_config="base",
    beamng_parts_mode="CONFIG",
    use_common=True,
    beamng_materials="PBR",
)
assert ok and not errs, f"Import failed: {errs} / {warns}"
bpy.context.view_layer.update()

# 3a. 4x wheels: linked duplicates sharing 1 Mesh datablock, at exact mirrored positions & rotations
rims = [o for o in bpy.data.objects if o.name.startswith("common_rim_15")]
assert len(rims) == 4, f"Expected 4 linked wheel objects, got {[o.name for o in rims]}"
assert len({o.data.as_pointer() for o in rims}) == 1, "Wheels must share a single Mesh datablock!"
assert rims[0].data.users == 4, f"Expected mesh users == 4, got {rims[0].data.users}"
rim_locs = sorted(tuple(round(v, 3) for v in o.matrix_world.translation) for o in rims)
expected_rim_locs = sorted([
    (-0.728, -1.25, 0.288),
    (0.728, -1.25, 0.288),
    (-0.728, 1.25, 0.288),
    (0.728, 1.25, 0.288),
])
assert rim_locs == expected_rim_locs, f"Rim locations {rim_locs} != {expected_rim_locs}"
# Check right-side rims rotated Z=180 (local +X vertex maps to -X in world)
for o in rims:
    v1_world = o.matrix_world @ Vector((1.0, 0.0, 0.0)) - o.matrix_world.translation
    if o.matrix_world.translation.x < 0:
        assert approx_vec(v1_world, (-1.0, 0.0, 0.0)), f"Right wheel rotation wrong: {v1_world}"
    else:
        assert approx_vec(v1_world, (1.0, 0.0, 0.0)), f"Left wheel rotation wrong: {v1_world}"
# Verify wheels are NOT under 'Needs placement'
for o in rims:
    for c in o.users_collection:
        assert c.name != "Needs placement", f"Placed wheel {o.name} should not be in Needs placement"
print("  PASS 2_four_linked_wheels_mirrored_nodeOffset")

# 3b. No-pos flexbody under nodeOffset (no X mirroring) + ignoreNodeOffset
ob_nopos = bpy.data.objects["car_nopos_mesh"]
assert approx_vec(ob_nopos.matrix_world.translation, (0.0, 0.60, 0.20)), ob_nopos.matrix_world.translation
ob_ign = bpy.data.objects["car_ign_mesh"]
assert approx_vec(ob_ign.matrix_world.translation, (0.0, 0.10, 0.0)), ob_ign.matrix_world.translation
print("  PASS 3_nopos_and_ignoreNodeOffset")

# 3c. Multi-axis ZXY rot + scale (autobello roof spare wheel case)
ob_spare = bpy.data.objects["car_spare_mesh"]
v1_spare = ob_spare.matrix_world @ Vector((1.0, 0.0, 0.0))
exp_v1 = Vector((0.0, 0.904, 1.475)) + Vector((0.0, 0.8 * math.cos(math.radians(70.0)), 0.8 * math.sin(math.radians(70.0))))
assert approx_vec(v1_spare, exp_v1), f"Spare vertex {v1_spare} != {exp_v1}"
print("  PASS 4_multiaxis_ZXY_rot_and_scale")

# 3d. materialOverride on linked-duplicate brake discs
discs = sorted([o for o in bpy.data.objects if o.name.startswith("common_disc")], key=lambda o: o.matrix_world.translation.x)
assert len(discs) == 2, f"Expected 2 brake discs, got {len(discs)}"
assert discs[0].data is discs[1].data, "Brake discs must share one Mesh datablock!"
assert discs[0].material_slots[0].link == "OBJECT" and discs[1].material_slots[0].link == "OBJECT"
assert discs[0].material_slots[0].material.name == "disc_brake_FR", discs[0].material_slots[0].material.name
assert discs[1].material_slots[0].material.name == "disc_brake_FL", discs[1].material_slots[0].material.name
# Verify .dae export handles linked duplicates with per-object materialOverride cleanly
out_dae = os.path.join(tmpdir, "car17_out.dae")
res_exp = bpy.ops.wm.collada_export(filepath=out_dae, include_animations=False)
assert "FINISHED" in res_exp, res_exp
dae_txt = open(out_dae, encoding="utf-8").read()
assert "disc_brake_FR" in dae_txt and "disc_brake_FL" in dae_txt, "Overridden materials missing in exported .dae!"
print("  PASS 5_materialOverride_linked_duplicates_and_dae_export")

# 3e. Prop placement (gated by picker.PLACE_PROPS; 1.8 scope)
from io_scene_collada.beamng import picker as _beamng_picker

ob_steer = bpy.data.objects.get("common_steer")
assert ob_steer is not None, "Expected steering prop to be imported"
# Prop rest-pose placement is 1.8 scope; these values are the current output, not yet verified against the game.
if _beamng_picker.PLACE_PROPS:
    assert ob_steer.get("beamng_placed") is True, "Expected steering prop to be placed"
    assert not any(c.name == "Needs placement" for c in ob_steer.users_collection), ob_steer.users_collection
    print("  PASS 6_prop_placed_into_part_collection")
else:
    assert not ob_steer.get("beamng_placed"), "Prop must not be tagged placed when PLACE_PROPS is False"
    root_c17 = next(c for c in bpy.data.collections if c.get("beamng_vehicle") == "car17")
    np_c17 = next((c for c in root_c17.children if c.name == "Needs placement"), None)
    assert np_c17 is not None and ob_steer in list(np_c17.all_objects), (np_c17, ob_steer.users_collection)
    assert ob_steer.matrix_world.translation.length < 1e-5, ob_steer.matrix_world.translation
    print("  PASS 6_prop_stays_in_needs_placement")

# 3f. JBeam node debug overlay data + toggle lifecycle
root_coll = next(c for c in bpy.data.collections if c.get("beamng_vehicle") == "car17")
assert root_coll.get(JBEAM_NODE_COUNT_PROP) == 7, root_coll.get(JBEAM_NODE_COUNT_PROP)
raw_nodes = root_coll.get(JBEAM_NODES_PROP)
assert isinstance(raw_nodes, str) and len(raw_nodes) > 10
parsed_nodes = deserialize_jbeam_nodes(raw_nodes)
by_nid = {nid: pos for nid, pos, _pn in parsed_nodes}
assert approx_vec(by_nid["wfl1"], (0.728, -1.25, 0.288)), by_nid["wfl1"]
assert approx_vec(by_nid["wfr1"], (-0.728, -1.25, 0.288)), by_nid["wfr1"]
assert approx_vec(by_nid["wrl1"], (0.728, 1.25, 0.288)), by_nid["wrl1"]
assert approx_vec(by_nid["wrr1"], (-0.728, 1.25, 0.288)), by_nid["wrr1"]
scene_nodes = collect_scene_jbeam_nodes(bpy.context.scene)
assert len(scene_nodes) == 7, len(scene_nodes)

# Toggle overlay on and off cleanly in headless Blender
bpy.context.scene.collada_beamng_show_nodes = True
bpy.context.scene.collada_beamng_show_node_labels = True
bpy.context.scene.collada_beamng_nodes_active_only = True
bpy.context.scene.collada_beamng_show_nodes = False
print("  PASS 7_jbeam_node_overlay_data_and_toggle")

# 3g. Public API wm.collada_beamng_import_part places repeated flexbodies + materialOverride
reset()
res_ip = bpy.ops.wm.collada_beamng_import_part(
    filepath=car_zip,
    part_name="car17_brake_F",
    slot_path="/brake_F/",
    use_common=True,
)
assert "FINISHED" in res_ip, res_ip
bpy.context.view_layer.update()
part_discs = sorted([o for o in bpy.data.objects if o.name.startswith("common_disc")], key=lambda o: o.matrix_world.translation.x)
assert len(part_discs) == 2 and part_discs[0].data is part_discs[1].data
assert approx_vec(part_discs[0].matrix_world.translation, (-0.72, -1.25, 0.288))
assert approx_vec(part_discs[1].matrix_world.translation, (0.72, -1.25, 0.288))
assert part_discs[0].material_slots[0].material.name == "disc_brake_FR"
assert part_discs[1].material_slots[0].material.name == "disc_brake_FL"
print("  PASS 8_import_part_api_placement_and_materialOverride")

# Clean unregister check
# --- 9. Regression checks for disable rows, dynamic materialOverride/node IDs, and hidden collection overlay ---
idx_dyn = PartIndex()
idx_dyn.add_jbeam_text(json.dumps({
    "dyn_main": {
        "slotType": "main",
        "components": {"useLow": True, "upfit": {"mat": "tanker_chrome"}},
        "slots2": [
            ["name", "allowTypes", "denyTypes", "default", "description"],
            ["occ_FL", ["occ"], [], "occ_part", "FL", {"nodeMove": {"x": 0.35, "y": 0.1, "z": 0.5}, "variables": {"$seatID": "FL", "$lightMat": "lamp_amber"}}],
            ["occ_FR", ["occ"], [], "occ_part", "FR", {"nodeMove": {"x": -0.35, "y": 0.1, "z": 0.5}, "variables": {"$seatID": "FR", "$lightMat": "lamp_blue"}}],
        ],
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": "b"},
            ["b0", 0.0, 0.0, 0.0],
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["box_std", ["b"], [], {"disable": "$= $components.useLow == true"}],
            ["box_low", ["b"], [], {"disable": "$= $components.useLow ~= true"}],
            ["tank_mesh", ["b"], [], {"materialOverride": [["base_m", "$=$components.upfit.mat"]]}],
        ],
    },
    "occ_part": {
        "slotType": "occ",
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": "$='grp_'..$seatID"},
            ["$='nd_'..$seatID", 0.0, 0.0, 0.0],
            ["nd_disabled", 0.0, 0.0, 0.0, {"disable": True}],
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["occ_mesh", ["$='grp_'..$seatID"], [], {"materialOverride": [["lamp_base", "$lightMat"]]}],
        ],
    },
}), "vehicles/dyn/dyn.jbeam")
pc_dyn = parse_pc('{"format": 2, "parts": {}}', "vehicles/dyn/base.pc")
res_dyn = resolve_config(pc_dyn, idx_dyn.parts, {}, own_meshes={"box_std", "box_low", "tank_mesh", "occ_mesh"})
m_names_dyn = [m.name for m in res_dyn.meshes]
assert "box_std" not in m_names_dyn and "box_low" in m_names_dyn, f"disable row failed: {m_names_dyn}"
tank_rm = next(m for m in res_dyn.meshes if m.name == "tank_mesh")
assert tank_rm.material_overrides == (("base_m", "tanker_chrome"),), tank_rm.material_overrides
occ_rms = [m for m in res_dyn.meshes if m.name == "occ_mesh"]
assert {m.material_overrides for m in occ_rms} == {(("lamp_base", "lamp_amber"),), (("lamp_base", "lamp_blue"),)}
assert {m.groups for m in occ_rms} == {("grp_FL",), ("grp_FR",)}
node_map_dyn = {n.id: (n.pos, n.groups) for n in res_dyn.nodes}
assert "nd_FL" in node_map_dyn and "nd_FR" in node_map_dyn and "nd_disabled" not in node_map_dyn, node_map_dyn
assert approx_vec(node_map_dyn["nd_FL"][0], (0.35, 0.1, 0.5))
assert approx_vec(node_map_dyn["nd_FR"][0], (-0.35, 0.1, 0.5))

# Overlay skips excluded collections
reset()
ok_ov, _s, _w, _e = execute_beamng_import(
    bpy.context, filepath=car_zip, cdae_mode=False, beamng_config="base", beamng_parts_mode="CONFIG", use_common=True
)
assert ok_ov
assert len(collect_scene_jbeam_nodes(bpy.context.scene, bpy.context.view_layer)) == 7
rc_ov = next(c for c in bpy.data.collections if c.get("beamng_vehicle") == "car17")
lc_ov = next(ch for ch in bpy.context.view_layer.layer_collection.children if ch.collection == rc_ov)
lc_ov.exclude = True
assert len(collect_scene_jbeam_nodes(bpy.context.scene, bpy.context.view_layer)) == 0
lc_ov.exclude = False
assert len(collect_scene_jbeam_nodes(bpy.context.scene, bpy.context.view_layer)) == 7
print("  PASS 9_disable_rows_dynamic_overrides_nodes_and_hidden_overlay")

io_scene_collada.unregister()
io_scene_collada.register()
print("ALL 1.7 FLEXBODY + OVERLAY TESTS PASSED!")
"""


def main() -> int:
    blender = find_blender5()
    with tempfile.TemporaryDirectory(prefix="dae_v170_") as tmpdir:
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
